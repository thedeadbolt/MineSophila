"""Live control: replay, run-live and drive-student."""

import argparse
import json
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.adapters.honey_factory import CONTEXT_NAMES
from fly_brain.cli.actions import CNN_GRU_FORMAT, GRU_FORMAT
from fly_brain.cli.build import (
    blind_port_values,
    build_connectome,
    clip_clearance_head,
    connectome_clip_batch,
    load_connectome_clip_config,
    optional_action_head,
    pen_self_motion_signs,
    touch_neurons,
    touch_port_sides,
)
from fly_brain.cli.common import (
    COMPARED_ACTION_COLUMNS,
    git_revision,
    mean_or_none,
)
from fly_brain.cli.inputs import check_cache_frontend, connectome_frontend, sensor_layout
from fly_brain.connectome import (
    BrainParameters,
    ConnectomeGraph,
    NetworkComponent,
)
from fly_brain.datasets import (
    CachedClipDataset,
)
from fly_brain.datasets.clips import RAW_RECEPTOR_KIND
from fly_brain.datasets.eye_image import EYE_IMAGE_CHANNELS, fly_eye_grid
from fly_brain.experiments import load_checkpoint
from fly_brain.eye import fly_lattice
from fly_brain.live import ActionMapper, AgentStep, BrainAgent, FrameEncoder, run_episode
from fly_brain.live.agent import CnnGruAgent, ConstantAgent, RecurrentActionAgent
from fly_brain.live.dagger import DaggerRecorder
from fly_brain.live.encoder import EyeImageEncoder, PanoramaEncoder, ReceptorEncoder
from fly_brain.live.episode import StepPolicy
from fly_brain.live.inputs import EpisodeInputs
from fly_brain.live.launch import GameSession, live_control_command
from fly_brain.live.policy import Agent
from fly_brain.live.reflex import AvoidanceReflex
from fly_brain.live.student import answer_student
from fly_brain.live.video import EpisodeVideo
from fly_brain.models import (
    ConnectomeClipModel,
    ConnectomeModelConfig,
    SpatialBatch,
)
from fly_brain.models.cnn_gru import CnnGruActionModel, CnnGruConfig, cnn_gru_parameters_from_numpy
from fly_brain.models.connectome_clips import without_egocentric
from fly_brain.models.perception_cnn import (
    PerceptionCnn,
    PerceptionCnnConfig,
    PerceptionParameters,
    perception_parameters_from_numpy,
)
from fly_brain.models.temporal import RecurrentActionModel, RecurrentParameters
from fly_brain.navigation.factory import default_factory
from fly_brain.navigation.perception import CnnPerception, ReadoutPerception
from fly_vision.config import FlyVisionConfig
from fly_vision.eye import FlyEye
from fly_vision.projection import honey_factory_panorama, to_unit
from honey_factory_tools.clips import iter_clips
from honey_factory_tools.control import ControlClient
from honey_factory_tools.student import StudentClient


@dataclass(frozen=True)
class _LiveSession:
    model: ConnectomeClipModel
    parameters: BrainParameters
    encoder: FrameEncoder
    model_config: ConnectomeModelConfig
    graph: ConnectomeGraph
    components: dict[str, NetworkComponent]


def _live_eye(args: argparse.Namespace) -> FlyEye:
    return FlyEye(
        fly_lattice(),
        honey_factory_panorama(args.width, args.height),
        FlyVisionConfig(),
        cache_dir=args.matrix_cache,
    )


class _Encoder(Protocol):
    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class _LiveController:
    """What run-live drives: an encoder, a fresh agent per run, and its action columns."""

    kind: str
    encoder: _Encoder
    agent: Callable[[], Agent]
    columns: tuple[int, ...]
    session: _LiveSession | None = None  # connectome runs only


def _context_indexes(report: Mapping[str, Any]) -> tuple[int, ...]:
    names = cast(list[str], cast(dict[str, Any], report["model"]).get("context_columns", []))
    return tuple(CONTEXT_NAMES.index(name) for name in names)


def _live_controller(args: argparse.Namespace) -> _LiveController:
    """The run in ``--run-dir``: a connectome, the receptor GRU or the CNN + GRU (audit 2)."""
    config = cast(dict[str, Any], json.loads((args.run_dir / "config.json").read_text()))
    kind = config.get("format")
    if kind == "fly-brain-connectome-clip-experiment-v1":
        if args.connectome_root is None:
            raise ValueError("a connectome run needs --connectome-root")
        session = _live_session(args)
        head = session.model.action_head
        assert head is not None
        return _LiveController(
            "connectome",
            session.encoder,
            lambda: BrainAgent(
                session.model,
                without_egocentric(session.parameters)
                if args.knockout_egocentric
                else session.parameters,
            ),
            head.columns,
            session,
        )
    report = cast(dict[str, Any], json.loads((args.run_dir / "report.json").read_text()))
    model = cast(dict[str, Any], report["model"])
    columns = _context_indexes(report)
    values, _ = load_checkpoint(args.run_dir / "checkpoint.npz")
    scales = tuple(float(v) for v in model["action_scales"])
    if kind == GRU_FORMAT:
        if model.get("input_kind") != RAW_RECEPTOR_KIND:
            raise ValueError(
                "live, a GRU run must read raw receptors; this one read "
                f"{model.get('input_kind')!r}"
            )
        parameters = RecurrentParameters(**cast(Any, values))
        gru = RecurrentActionModel(int(model["input_width"]), scales, int(model["hidden_width"]))
        eye = _live_eye(args)
        encoder = ReceptorEncoder(eye, np.asarray(eye.sm.valid, np.bool_), columns)
        return _LiveController(
            "receptor_gru",
            encoder,
            lambda: RecurrentActionAgent(gru, parameters, COMPARED_ACTION_COLUMNS),
            COMPARED_ACTION_COLUMNS,
        )
    if kind == CNN_GRU_FORMAT:
        panorama = cast(dict[str, Any], model["panorama"])
        is_eye = list(panorama.get("channels", [])) == list(EYE_IMAGE_CHANNELS)
        factor = int(panorama.get("factor", 0))
        if not is_eye and (
            args.width // factor != panorama["shape"][2]
            or args.height // factor != panorama["shape"][1]
        ):
            raise ValueError("the live capture size does not give the run's panorama size")
        cnn = CnnGruActionModel(
            (int(panorama["shape"][1]), int(panorama["shape"][2])),
            len(columns),
            scales,
            CnnGruConfig(
                tuple(int(w) for w in model["widths"]),
                int(model["feature_width"]),
                int(model["hidden_width"]),
            ),
        )
        weights = cnn_gru_parameters_from_numpy(cast(dict[str, Any], values))
        if list(panorama.get("channels", [])) == list(EYE_IMAGE_CHANNELS):
            # Trained on the fly-eye image (derive-eye-image): sample the eye, as the cache did.
            eye = _live_eye(args)
            layout = sensor_layout(args.layout_cache)
            grid = fly_eye_grid(
                layout.directions, int(panorama["shape"][1]), int(panorama["shape"][2])
            )
            return _LiveController(
                "cnn_gru_eye",
                EyeImageEncoder(eye, np.asarray(eye.sm.valid, np.bool_), grid, columns),
                lambda: CnnGruAgent(cnn, weights, COMPARED_ACTION_COLUMNS),
                COMPARED_ACTION_COLUMNS,
            )
        return _LiveController(
            "cnn_gru",
            PanoramaEncoder(factor, columns),
            lambda: CnnGruAgent(cnn, weights, COMPARED_ACTION_COLUMNS),
            COMPARED_ACTION_COLUMNS,
        )
    raise ValueError(f"run-live cannot drive a run of format {kind!r}")


def _live_session(args: argparse.Namespace, *, perception: bool = False) -> _LiveSession:
    """The trained run's model and the frame encoder its port-value cache was built with. A
    run used as perception (endgame E3) needs no action head."""
    model_config, transitions, _ = load_connectome_clip_config(args.run_dir / "config.json")
    if not perception and not model_config.action_components:
        raise ValueError("live control needs a run trained with an action head")
    layout = sensor_layout(args.layout_cache)
    graph, _, components, input_map, compiler = build_connectome(
        layout, args.connectome_root, model_config
    )
    brain = compiler.compile()
    model = ConnectomeClipModel(
        brain,
        transitions,
        readout_signal=model_config.readout_signal,
        action_head=optional_action_head(brain, components, model_config, graph),
        clearance_head=clip_clearance_head(brain, components, model_config),
    )
    values, _ = load_checkpoint(args.run_dir / "checkpoint.npz")
    # Audit 3: live must see through the frontend the run's training cache was built with.
    trained = cast(dict[str, Any], json.loads((args.run_dir / "report.json").read_text()))
    check_cache_frontend(model_config, cast(dict[str, Any], trained["dataset"]["sensory_features"]))
    frontend, _ = connectome_frontend(model_config, layout, input_map)
    lattice = fly_lattice()
    eye = _live_eye(args)
    pen = model_config.self_motion_input == "pen_yaw"

    def transform(batch: SpatialBatch) -> NDArray[np.float32]:
        return blind_port_values(frontend.transform(batch), model_config)

    encoder = FrameEncoder(
        eye,
        transform,
        valid=np.asarray(eye.sm.valid, dtype=np.bool_),
        directions=to_unit(lattice.direction_deg[:, 0], lattice.direction_deg[:, 1]),
        self_motion_signs=pen_self_motion_signs(graph) if pen else None,
        self_motion_scale=model_config.self_motion_scale if pen else 0.0,
        touch_sides=(
            touch_port_sides(graph, touch_neurons(components))
            if model_config.touch_input == "ascending"
            else None
        ),
        touch_scale=model_config.touch_scale,
    )
    return _LiveSession(
        model, BrainParameters(**cast(Any, values)), encoder, model_config, graph, components
    )


def replay_clip_command(args: argparse.Namespace) -> int:
    """Deterministic replay: recorded frames through the live path, against the offline path."""
    session = _live_session(args)
    cache = CachedClipDataset.load(args.port_cache)
    if args.clip_id not in cache.clip_ids:
        raise ValueError(f"clip {args.clip_id!r} is not in the port cache")
    index = cache.clip_ids.index(args.clip_id)
    split = cache.splits[index]
    row = [i for i, name in enumerate(cache.splits) if name == split].index(index)
    batch = connectome_clip_batch(
        cache, split, session.model_config, session.graph, session.components
    )
    length = int(batch.time_mask[row].sum())
    cached = batch.features[row, :length]
    offline = session.model.run(
        session.parameters, cached[None], batch.time_mask[row : row + 1, :length]
    )
    offline_actions = session.model.predict_actions(
        session.parameters, cached[None], batch.time_mask[row : row + 1, :length]
    )[0]
    clip = next(
        (c for c in iter_clips(args.dataset) if str(c.record["clip_id"]) == args.clip_id), None
    )
    if clip is None:
        raise ValueError(f"clip {args.clip_id!r} is not in {args.dataset}")
    agent = BrainAgent(session.model, session.parameters)
    ports: list[NDArray[np.float32]] = []
    steps: list[AgentStep] = []
    encode_seconds: list[float] = []
    step_seconds: list[float] = []
    for frame in clip.frames():
        labels = frame.labels.get("tick_labels")
        if labels is None:
            continue
        started = time.perf_counter()
        values = session.encoder.encode(np.asarray(frame.rgb, dtype=np.uint8), labels["senses"])
        encoded = time.perf_counter()
        steps.append(agent.step(values))
        encode_seconds.append(encoded - started)
        step_seconds.append(time.perf_counter() - encoded)
        ports.append(values)
    if len(ports) != length:
        raise ValueError(f"replayed {len(ports)} tick frames, the cache holds {length}")
    live_ports = np.stack(ports)
    report = {
        "format": "fly-brain-replay-report-v1",
        "git_revision": git_revision(),
        "run_dir": str(args.run_dir),
        "clip_id": args.clip_id,
        "frames": length,
        "max_abs_port_difference": float(np.max(np.abs(live_ports - cached))),
        "max_abs_action_difference": float(
            np.max(np.abs(np.stack([s.actions for s in steps]) - offline_actions))
        ),
        "max_abs_presence_difference": float(
            np.max(
                np.abs(
                    np.array([s.presence_probability for s in steps])
                    - offline.presence_probability[0]
                )
            )
        ),
        "max_abs_direction_difference": float(
            np.max(np.abs(np.stack([s.direction for s in steps]) - offline.direction[0]))
        ),
        "latency_ms": {
            "encode_median": 1000 * float(np.median(encode_seconds)),
            "agent_step_median": 1000 * float(np.median(step_seconds[1:] or step_seconds)),
            "agent_first_step": 1000 * step_seconds[0],
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


def _scene_indexes(value: str) -> list[int]:
    first, separator, last = value.partition("-")
    if separator:
        return list(range(int(first), int(last) + 1))
    return [int(item) for item in value.split(",") if item.strip()]


def _pitch_limits(value: str | None) -> tuple[float, float] | None:
    if value is None:
        return None
    low, separator, high = value.partition(",")
    if not separator:
        raise ValueError(f"--pitch-limits must be LOW,HIGH, got {value!r}")
    return float(low), float(high)


class _LockedEncoder:
    """One frame encoder shared by several student threads, one frame at a time."""

    def __init__(self, encoder: FrameEncoder) -> None:
        self.encoder = encoder
        self.lock = threading.Lock()

    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]:
        with self.lock:
            return self.encoder.encode(rgb, senses)


def _student_motor(dataset_config: Path) -> dict[str, float]:
    """The dataset's motor limits: its clips.motor over the mod's defaults."""
    motor = {
        "max_turn_rate": 9.0,
        "max_turn_accel": 1.8,
        "max_pitch_rate": 6.0,
        "max_pitch_accel": 1.2,
    }
    values = cast(dict[str, Any], json.loads(dataset_config.read_text()))
    clips = cast(dict[str, Any], values.get("clips") or {})
    if clips.get("student") is not True:
        raise ValueError("drive-student needs a dataset config with clips.student: true")
    motor.update({k: float(v) for k, v in cast(dict[str, Any], clips.get("motor") or {}).items()})
    return motor


def drive_student_command(args: argparse.Namespace) -> int:
    """Run honey-factory-tools generate on a student config and answer every student link."""
    if args.run_dir is None:
        raise ValueError("drive-student needs --run-dir")
    motor = _student_motor(args.dataset_config)
    session = _live_session(args)
    head = session.model.action_head
    assert head is not None
    mapper = ActionMapper(head.columns, motor, pitch_limits=_pitch_limits(args.pitch_limits))
    encoder = _LockedEncoder(session.encoder)
    mod = args.mod_dir.resolve()
    files = [
        mod / "build" / "run" / f"instance-{i}" / "honey-factory-student.json"
        for i in range(args.instances)
    ]
    for file in files:
        file.unlink(missing_ok=True)
    args.root.mkdir(parents=True, exist_ok=True)
    log = (args.root / "generate.log").open("w")
    command = [
        "uv",
        "run",
        "honey-factory-tools",
        "generate",
        "--instances",
        str(args.instances),
        "--root",
        str(args.root.resolve()),
        "--project",
        str(mod),
        str(args.dataset_config.resolve()),
    ]
    generator = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    summaries: list[dict[str, int]] = []
    errors: list[BaseException] = []

    def drive(file: Path) -> None:
        try:
            deadline = time.monotonic() + args.start_timeout
            while not file.exists():
                if generator.poll() is not None:
                    raise RuntimeError(f"generation ended before {file} appeared")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no {file} within {args.start_timeout:.0f} s")
                time.sleep(1.0)
            time.sleep(0.5)
            with StudentClient.connect(file) as client:
                agent = BrainAgent(session.model, session.parameters)
                summary = answer_student(client, encoder, agent, mapper)
            print(json.dumps({"instance": file.parent.name, **summary}), flush=True)
            summaries.append(summary)
        except BaseException as error:  # reported after the run
            errors.append(error)

    threads = [threading.Thread(target=drive, args=(file,), daemon=True) for file in files]
    for thread in threads:
        thread.start()
    code = generator.wait()
    for thread in threads:
        thread.join(timeout=30)
    log.close()
    total = {key: sum(s[key] for s in summaries) for key in ("clips", "reached", "ticks")}
    print(
        json.dumps({"generate_exit": code, **total, "errors": [str(e) for e in errors]}), flush=True
    )
    return 0 if code == 0 and not errors else 1


def _target_height(text: str) -> dict[str, Any] | None:
    """``--target-height``: "1-3" raises the honey 1 to 3 blocks (drawn per scene), "2" two
    blocks; "0" leaves it on the floor (no ``target`` in the reset)."""
    low, _, high = text.partition("-")
    bounds = [int(low), int(high or low)]
    if bounds == [0, 0]:
        return None
    return {"height_blocks": bounds if bounds[0] != bounds[1] else bounds[0]}


START_MODES = ("turned", "random", "behind", "no_honey")
#: Clip lengths the start modes match (``ClipSettings``: search and no-honey clips last 400).
_MODE_STEPS = {"turned": 200, "random": 200, "behind": 400, "no_honey": 400}


@dataclass(frozen=True)
class StartPlan:
    turn_deg: float
    honey: bool
    max_steps: int


def start_plan(
    mode: str, *, seed: int, scene_index: int, turn_deg: float, max_steps: int | None
) -> StartPlan:
    """How an episode starts (audit 12), from the scene's first viewpoint, which faces the honey:
    ``turned``, ``turn_deg`` to a side fixed by seed and scene (the standard); ``random``, a
    heading drawn from seed and scene; ``behind``, 175° to that side, so the honey starts in the
    blind sector behind (vision covers 310°); ``no_honey``, the same scene without honey,
    turned like ``turned``. ``max_steps`` defaults to the matching clip length."""
    if mode not in START_MODES:
        raise ValueError(f"unknown start mode {mode!r}; choose from {START_MODES}")
    sign = _turn_sign(seed, scene_index)
    turn = {
        "turned": sign * turn_deg,
        "random": float(np.random.default_rng([seed, scene_index, 1]).uniform(-179.0, 179.0)),
        "behind": sign * 175.0,
        "no_honey": sign * turn_deg,
    }[mode]
    return StartPlan(turn, mode != "no_honey", max_steps or _MODE_STEPS[mode])


def wilson_interval(
    successes: int, episodes: int, z: float = 1.96
) -> tuple[float | None, float | None]:
    """The 95% Wilson score interval of a success rate."""
    if episodes == 0:
        return None, None
    rate = successes / episodes
    centre = (rate + z * z / (2 * episodes)) / (1 + z * z / episodes)
    half = z * np.sqrt(rate * (1 - rate) / episodes + z * z / (4 * episodes**2))
    half /= 1 + z * z / episodes
    return float(centre - half), float(centre + half)


def _rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reached = sum(bool(r["reached"]) for r in rows)
    return {
        "episodes": len(rows),
        "success_rate": reached / len(rows) if rows else None,
        "success_interval": list(wilson_interval(reached, len(rows))),
    }


def live_breakdown(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Success with a 95% interval, overall and by start distance and honey height (audit 12)."""
    from fly_brain.tasks.breakdown import DISTANCE_BANDS

    scored = [r for r in results if r.get("start_distance") is not None]
    overall = _rate(scored)
    bands: dict[str, Any] = {}
    for label, (low, high) in DISTANCE_BANDS:
        rows = [r for r in scored if low <= float(r["start_distance"]) < high]
        bands[label] = _rate(rows) if rows else None
    heights: dict[str, Any] = {}
    for row in scored:
        if row.get("honey_height_blocks") is not None:
            heights.setdefault(str(round(float(row["honey_height_blocks"]))), []).append(row)
    return {
        **overall,
        "by_start_distance": bands,
        "by_honey_height": {key: _rate(rows) for key, rows in sorted(heights.items())},
    }


def check_live_seed(seed: int, run_report: Mapping[str, Any]) -> None:
    """Live scenes are built like dataset scenes, so the training seed would replay them."""
    dataset = cast(dict[str, Any], run_report.get("dataset") or {})
    training = dataset.get("source_seed")
    if training is not None and int(training) == seed:
        raise ValueError(
            f"live seed {seed} is the training dataset's seed: the episodes would be training "
            "scenes; choose another --seed"
        )


def _turn_sign(seed: int, scene_index: int) -> float:
    """Left (-1) or right (+1) for an episode's turned start, fixed by seed and scene."""
    return float(np.random.default_rng([seed, scene_index]).choice([-1.0, 1.0]))


def load_perception_run(run: Path) -> tuple[PerceptionCnn, PerceptionParameters]:
    """A train-perception run's model and trained parameters."""
    values, _ = load_checkpoint(run / "checkpoint.npz")
    report = cast(dict[str, Any], json.loads((run / "report.json").read_text()))
    model_report = cast(dict[str, Any], report["model"])
    height, width = (int(v) for v in model_report["image_shape"])
    model = PerceptionCnn(
        (height, width),
        PerceptionCnnConfig(
            tuple(int(w) for w in model_report["widths"]),
            int(model_report["feature_width"]),
            # Runs from before endgame E1d have no "direction": the bearing-only head.
            str(model_report.get("direction", "bearing")),
        ),
    )
    return model, perception_parameters_from_numpy(values)


def eye_image_function(
    args: argparse.Namespace, height: int, width: int
) -> Callable[[NDArray[np.uint8]], NDArray[np.uint8]]:
    """The fly-eye image of a full-resolution panorama frame, as derive-eye-image built the
    training caches (needs ``matrix_cache``, ``layout_cache``, ``width`` and ``height``)."""
    eye = _live_eye(args)
    grid = fly_eye_grid(sensor_layout(args.layout_cache).directions, height, width)
    encoder = EyeImageEncoder(eye, np.asarray(eye.sm.valid, np.bool_), grid, ())

    def to_image(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        pixels = encoder.encode(frame, {})
        return np.rint(pixels).clip(0, 255).astype(np.uint8).reshape(height, width, 3)

    return to_image


def _cnn_perception(args: argparse.Namespace, config: Mapping[str, Any]) -> CnnPerception:
    """Navigation A step 6: a train-perception run behind the Perception interface, sampling
    the fly-eye image live as derive-eye-image did for its training cache."""
    model, parameters = load_perception_run(Path(str(config["run_dir"])))
    height, width = model.image_shape
    return CnnPerception(model, parameters, eye_image_function(args, height, width))


def _connectome_perception(
    args: argparse.Namespace, config: Mapping[str, Any]
) -> ReadoutPerception:
    """The fly's connectome visual system as perception (ADR 0038, endgame E3): a trained
    connectome run's encoder and brain, through ReadoutPerception, which reads its honey
    readout (presence and direction from the visual projection neurons) at the run's selected
    presence threshold. The run needs no action head."""
    run_dir = Path(str(config["run_dir"]))
    run_args = argparse.Namespace(**{**vars(args), "run_dir": run_dir})
    session = _live_session(run_args, perception=True)
    report = cast(dict[str, Any], json.loads((run_dir / "report.json").read_text()))
    threshold = float(report["training"]["selected_presence_threshold"])
    return ReadoutPerception(
        session.encoder, BrainAgent(session.model, session.parameters), threshold=threshold
    )


def run_live_command(args: argparse.Namespace) -> int:
    """Closed-loop episodes; truth (privileged connections) only scores them."""
    policy: StepPolicy | None = None
    policy_config = (
        cast(dict[str, Any], json.loads(args.policy.read_text()))
        if getattr(args, "policy", None) is not None
        else {"policy": "end_to_end"}
    )
    if policy_config.get("policy") == "end_to_end" and "run_dir" in policy_config:
        args.run_dir = Path(policy_config["run_dir"])
    if policy_config.get("policy") != "end_to_end":
        # ADR 0038: a modular policy, built from its config; no trained end-to-end model.
        factory = default_factory()
        factory.register_perception("cnn", lambda config, context: _cnn_perception(args, config))
        factory.register_perception(
            "connectome", lambda config, context: _connectome_perception(args, config)
        )
        policy = factory.build(policy_config, context=vars(args))
        controller = _LiveController(
            f"modular:{args.policy.stem}",
            PanoramaEncoder(1, ()),
            lambda: ConstantAgent(np.zeros(3, np.float32)),
            COMPARED_ACTION_COLUMNS,
        )
        trained: dict[str, Any] = {"policy_config": policy_config}
    else:
        if args.run_dir is None:
            raise ValueError("run-live needs --run-dir or --policy")
        controller = _live_controller(args)
        trained = cast(dict[str, Any], json.loads((args.run_dir / "report.json").read_text()))
    check_live_seed(args.seed, trained)
    if args.record_dagger is not None and args.teacher_kind is None:
        raise ValueError("--record-dagger needs --teacher-kind, the training data's teacher")
    scene = json.loads(args.scene)
    capture = {
        "mode": "PANORAMA_310",
        "width": args.width,
        "height": args.height,
        "cube_face_size": args.cube_face_size,
    }
    columns = controller.columns
    agent: Agent = controller.agent()
    if controller.kind != "connectome" and (args.record_dagger or args.inputs):
        raise ValueError("--record-dagger and --inputs need a connectome run")
    if args.avoidance_reflex and controller.kind != "connectome":
        raise ValueError("the avoidance reflex needs a connectome run with a clearance readout")
    if args.control_policy == "mean-command":
        if args.port_cache is None:
            raise ValueError("--control-policy mean-command needs --port-cache")
        targets = CachedClipDataset.load(args.port_cache).action_targets("train")
        labelled = targets.actions[targets.mask][:, list(columns)]
        agent = ConstantAgent(labelled.mean(axis=0).astype(np.float32))
        print(f"control policy: mean teacher command {agent.actions.tolist()}", flush=True)
    if args.control_policy == "teacher":
        # The teacher drives; the brain is not run.
        agent = ConstantAgent(np.zeros(len(columns), dtype=np.float32))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = args.out_dir / "episodes.jsonl"
    recorder: DaggerRecorder | None = None
    if args.record_dagger is not None:
        if args.port_cache is None:
            raise ValueError("--record-dagger needs --port-cache (its sensory manifest)")
        manifest = CachedClipDataset.load(args.port_cache).metadata["sensory_features"]
        recorder = DaggerRecorder(
            sensory_manifest=cast(dict[str, Any], manifest),
            source=f"{args.run_dir.name}-r{args.dagger_round}-s{args.seed}",
        )
    results: list[dict[str, Any]] = []
    with ExitStack() as stack:
        if args.launch:
            run_dir = args.game_run_dir.resolve()
            game = stack.enter_context(
                GameSession(
                    live_control_command(
                        args.mod_dir.resolve(), run_dir, privileged=not args.student
                    ),
                    run_dir,
                    cwd=args.mod_dir.resolve(),
                    log=args.out_dir / "game.log",
                )
            )
            connection_file = game.connection_file
        elif args.connection_file is not None:
            connection_file = args.connection_file
        else:
            raise ValueError("give --connection-file, or --launch to start the game")
        connection = stack.enter_context(ControlClient.connect(connection_file))
        connection_privileged = connection.privileged
        if not connection.privileged:
            print("student connection: episodes cannot be scored for success", flush=True)
        mapper = ActionMapper(
            columns,
            cast(dict[str, float], connection.settings["motor"]),
            pitch_limits=_pitch_limits(args.pitch_limits),
        )
        reflex = None
        if args.avoidance_reflex:
            if 0 not in columns or 2 not in columns:
                raise ValueError("the avoidance reflex needs forward and turn-rate action columns")
            reflex = AvoidanceReflex(
                mapper.max_turn_rate,
                forward_index=columns.index(0),
                turn_index=columns.index(2),
            )
        for scene_index in _scene_indexes(args.scene_indexes):
            if recorder is not None and recorder.frames:
                # Keep what is recorded so far, beside the final file, in case the run fails.
                partial = cast(Path, args.record_dagger)
                recorder.save(partial.with_name(partial.name + ".partial.npz"))
            inputs = EpisodeInputs() if args.inputs and args.control_policy == "brain" else None
            video = (
                EpisodeVideo(
                    args.out_dir / "videos" / f"s{args.seed}-scene{scene_index}.mp4",
                    max_turn_rate=float(connection.settings["motor"]["max_turn_rate"]),
                )
                if args.video
                else None
            )
            plan = start_plan(
                args.start_mode,
                seed=args.seed,
                scene_index=scene_index,
                turn_deg=args.turn_before_deg,
                max_steps=args.max_steps,
            )
            target = _target_height(args.target_height) or {}
            if not plan.honey:
                target = {**target, "present": False}
            result = run_episode(
                connection,
                controller.encoder,
                agent,
                mapper,
                scene=scene,
                seed=args.seed,
                scene_index=scene_index,
                capture=capture,
                max_steps=plan.max_steps,
                reach_distance=args.reach_distance,
                turn_before_deg=plan.turn_deg,
                recorder=recorder,
                episode_id=f"dagger-r{args.dagger_round}-s{args.seed}-{scene_index}",
                reflex=reflex,
                teacher=args.teacher_kind,
                video=video,
                target=target or None,
                inputs=inputs,
                follow_teacher=args.control_policy == "teacher",
                policy=policy,
            )
            if video is not None:
                video.close()
            summary = {**result.summary(), "start_mode": args.start_mode}
            if inputs is not None:
                inputs.save(
                    args.out_dir / "inputs" / f"s{args.seed}-scene{scene_index}.npz",
                    {
                        **summary,
                        "run_dir": str(args.run_dir),
                        "layout_cache": args.layout_cache and str(args.layout_cache),
                        "connectome_root": str(args.connectome_root),
                    },
                )
            results.append(summary)
            with episodes_path.open("a") as stream:
                stream.write(json.dumps({**summary, "trace": result.trace}) + "\n")
            print(json.dumps(summary), flush=True)
    if recorder is not None:
        if not connection_privileged:
            raise ValueError("DAgger needs a privileged connection for the teacher's labels")
        final = cast(Path, args.record_dagger)
        recorder.save(final)
        final.with_name(final.name + ".partial.npz").unlink(missing_ok=True)
        print(f"DAgger: {recorder.frames} frames -> {final}", flush=True)
    scored = [r for r in results if r["min_distance"] is not None]
    report = {
        "format": "fly-brain-live-report-v1",
        "git_revision": git_revision(),
        "run_dir": str(args.run_dir),
        "policy": args.control_policy,
        "knockout_egocentric": bool(args.knockout_egocentric),
        # Audit 12: everything needed to tell two runs apart.
        "start_mode": args.start_mode,
        "arguments": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in sorted(vars(args).items())
        },
        "model_kind": controller.kind,
        "input_kind": trained.get("input_kind")
        or cast(dict[str, Any], trained.get("model") or {}).get("input_kind"),
        "training_dataset": cast(dict[str, Any], trained.get("dataset") or {}).get(
            "source_dataset_id"
        ),
        "training_seed": cast(dict[str, Any], trained.get("dataset") or {}).get("source_seed"),
        "scoring": live_breakdown(results),
        "turn_before_deg": args.turn_before_deg,
        "target_height": args.target_height,
        "capture": {"width": args.width, "height": args.height},
        "pitch_limits": _pitch_limits(args.pitch_limits),
        "turn_toward_fraction": mean_or_none([r["turn_toward_fraction"] for r in results]),
        "scene": scene,
        "seed": args.seed,
        "episodes": len(results),
        "privileged_scoring": bool(scored),
        "success_rate": (sum(r["reached"] for r in scored) / len(scored)) if scored else None,
        "failures": sum(r["failure"] is not None for r in results),
        "median_reach_step": (
            float(np.median([r["reach_step"] for r in results if r["reached"]]))
            if any(r["reached"] for r in results)
            else None
        ),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0
