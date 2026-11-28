"""One closed-loop episode: frame -> encoder -> brain -> bounded command, every tick (Slice 10).

The student sees only RGB and senses. ``truth``, present only on a privileged connection, is
used to score the episode (distance to the honey, success) and never reaches the brain.
"""

import itertools
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from fly_brain.live.actions import ActionMapper
from fly_brain.live.agent import AgentStep
from fly_brain.live.dagger import DaggerRecorder
from fly_brain.live.inputs import EpisodeInputs
from fly_brain.live.policy import Agent, Encoder, EndToEndPolicy
from fly_brain.live.reach import eye_distance, honey_bearing, reached
from fly_brain.live.reflex import AvoidanceReflex
from fly_brain.navigation.types import Observation as NavigationObservation
from honey_factory_tools.control import Command, ControlError, Observation


class Connection(Protocol):
    def reset(
        self,
        scene: Any,
        seed: int,
        capture: Any,
        start: Any = None,
        scene_index: int = 0,
        teacher: str | None = None,
        target: Any = None,
    ) -> Observation: ...

    def step(
        self,
        student: Command | None = None,
        teacher: Command | None = None,
        executed: str = "student",
    ) -> Observation: ...


class StepPolicy(Protocol):
    """A policy that reads the whole observation (ADR 0038's ``Policy``)."""

    def reset(self) -> None: ...

    def step(self, observation: NavigationObservation) -> AgentStep: ...


@dataclass
class EpisodeResult:
    scene: Any
    seed: int
    scene_index: int
    steps: int
    reached: bool
    reach_step: int | None
    failure: str | None
    min_distance: float | None
    final_distance: float | None
    trace: list[dict[str, float | str | None]] = field(
        default_factory=list[dict[str, float | str | None]]
    )
    turned_deg: float = 0.0

    def path_summary(self, still_ticks: int = 20) -> dict[str, Any]:
        """Audit 12: the start distance and honey height (for breakdowns), the horizontal path
        walked, and whether the last ``still_ticks`` moved less than half a block (no-honey
        episodes: does the brain stop or keep searching)."""
        first = self.trace[0] if self.trace else {}
        points = [
            (cast(float, row["x"]), cast(float, row["z"]))
            for row in self.trace
            if row.get("x") is not None and row.get("z") is not None
        ]
        steps = [float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in itertools.pairwise(points)]
        honey, feet = first.get("honey_y"), first.get("y")
        return {
            "start_distance": first.get("distance"),
            "honey_height_blocks": (
                None if honey is None or feet is None else float(honey) - 0.5 - float(feet)
            ),
            "path_blocks": float(sum(steps)) if points else None,
            "stopped": (
                bool(sum(steps[-still_ticks:]) < 0.5) if len(steps) >= still_ticks else None
            ),
        }

    def turn_toward_fraction(self, threshold_deg: float = 5.0) -> float | None:
        """Of the ticks where the honey lies more than ``threshold_deg`` off the heading and the
        fly turns, the fraction whose turn points towards it."""
        hits: list[bool] = []
        for row in self.trace:
            error, turn = row.get("yaw_error_deg"), row.get("turn_rate")
            if not isinstance(error, float | int) or not isinstance(turn, float | int):
                continue
            if abs(error) <= threshold_deg or turn == 0.0:
                continue
            hits.append(np.sign(error) == np.sign(turn))
        return float(np.mean(hits)) if hits else None

    def summary(self) -> dict[str, Any]:
        touches = [row.get("touch") for row in self.trace if row.get("touch") is not None]
        walls = [
            cast(float, row["wall_ahead_blocks"])
            for row in self.trace
            if row.get("wall_ahead_blocks") is not None
        ]
        encode = [float(v) for row in self.trace if (v := row.get("encode_ms")) is not None]
        agent = [float(v) for row in self.trace if (v := row.get("agent_ms")) is not None]
        return {
            **self.path_summary(),
            "scene": self.scene,
            "seed": self.seed,
            "scene_index": self.scene_index,
            "turned_deg": self.turned_deg,
            "steps": self.steps,
            "reached": self.reached,
            "reach_step": self.reach_step,
            "failure": self.failure,
            "min_distance": self.min_distance,
            "final_distance": self.final_distance,
            "turn_toward_fraction": self.turn_toward_fraction(),
            "touch_ticks": int(sum(cast(float, t) > 0 for t in touches)) if touches else None,
            "min_wall_ahead_blocks": min(walls) if walls else None,
            "encode_ms_median": float(np.median(encode)) if encode else None,
            "agent_ms_median": float(np.median(agent)) if agent else None,
        }


def _reach(observation: Observation, reach_distance: float) -> tuple[bool, float | None]:
    """#52: whether the fly has reached the honey (its eye within reach of the honey block,
    the honey in view; ``live.reach``) and the eye distance; (False, None) without truth."""
    truth = observation.truth
    if not isinstance(truth, dict):
        return False, None
    position, centre = truth.get("position"), truth.get("target_center")
    if not isinstance(position, list) or not isinstance(centre, list):
        return False, None
    feet, honey = cast(list[float], position), cast(list[float], centre)
    target = cast(dict[str, Any], truth.get("target") or {})
    pixels = target.get("visible_pixels")
    visible = float(pixels) if isinstance(pixels, int | float) else 0.0
    return (
        reached(feet, honey, visible_pixels=visible, reach_blocks=reach_distance),
        eye_distance(feet, honey),
    )


def _distance(observation: Observation) -> float | None:
    """Horizontal distance from the feet to the honey block's centre, the teacher's reach rule
    (TrackBehaviour.reached); None without a privileged truth or a target."""
    truth = observation.truth
    if not isinstance(truth, dict):
        return None
    position = truth.get("position")
    centre = truth.get("target_center")
    if not isinstance(position, list) or not isinstance(centre, list):
        return None
    feet = cast(list[float], position)
    honey = cast(list[float], centre)
    return float(np.hypot(honey[0] - feet[0], honey[2] - feet[2]))


def _yaw_error(observation: Observation) -> float | None:
    """The teacher's yaw error to the honey (Steering.toward): wrap(atan2(-dx, dz) - yaw) in
    degrees, positive when the honey lies to the right, the sign a turn towards it takes."""
    truth = observation.truth
    if not isinstance(truth, dict):
        return None
    position, centre, yaw = truth.get("position"), truth.get("target_center"), truth.get("yaw")
    if not isinstance(position, list) or not isinstance(centre, list):
        return None
    if not isinstance(yaw, int | float):
        return None
    feet = cast(list[float], position)
    honey = cast(list[float], centre)
    heading = np.degrees(np.arctan2(-(honey[0] - feet[0]), honey[2] - feet[2]))
    return float((heading - float(yaw) + 180.0) % 360.0 - 180.0)


def _bearing(direction: NDArray[np.float32]) -> float:
    """The honey bearing a policy reported, from its (forward, right, up) direction, in
    degrees, positive to the right (as ``yaw_error_deg``)."""
    vector = np.asarray(direction, np.float64)
    return float(np.degrees(np.arctan2(vector[1], vector[0])))


def _elevation(direction: NDArray[np.float32]) -> float:
    """The honey elevation a policy reported, degrees above the horizon (endgame E1d)."""
    vector = np.asarray(direction, np.float64)
    return float(np.degrees(np.arctan2(vector[2], np.hypot(vector[0], vector[1]))))


def _true_bearing(observation: Observation) -> dict[str, float | None]:
    """The honey's true azimuth and elevation, as the mod labels clip frames
    (``live.reach.honey_bearing``); None without truth."""
    truth = observation.truth
    empty: dict[str, float | None] = {"true_azimuth_deg": None, "true_elevation_deg": None}
    if not isinstance(truth, dict):
        return empty
    position, centre, yaw = truth.get("position"), truth.get("target_center"), truth.get("yaw")
    if not isinstance(position, list) or not isinstance(centre, list):
        return empty
    if not isinstance(yaw, int | float):
        return empty
    azimuth, elevation, _ = honey_bearing(
        cast(list[float], position), float(yaw), cast(list[float], centre)
    )
    return {"true_azimuth_deg": azimuth, "true_elevation_deg": elevation}


def _yaw(observation: Observation) -> float | None:
    truth = observation.truth
    value = truth.get("yaw") if isinstance(truth, dict) else None
    return float(value) if isinstance(value, int | float) else None


def _yaw_rate(observation: Observation) -> float:
    value = observation.senses.get("yaw_rate", 0.0)
    return float(value) if isinstance(value, int | float) else 0.0


def _turn_body(
    connection: Connection,
    observation: Observation,
    mapper: ActionMapper,
    degrees: float,
    *,
    tolerance: float = 2.0,
    max_ticks: int = 120,
) -> tuple[Observation, float]:
    """Turn the body by ``degrees`` (positive right) and let it come to rest.

    With a privileged truth, it steers on the true yaw with the teacher's braking rule
    (Steering.rate: at most sqrt(2 * accel * error)); otherwise it sums commanded rates.
    Returns the last observation and the angle actually turned.
    """
    start = _yaw(observation)
    accel = float(mapper.motor.get("max_turn_accel", mapper.max_turn_rate))
    turned = 0.0
    for _ in range(max_ticks):
        yaw = _yaw(observation)
        if start is not None and yaw is not None:
            turned = (yaw - start + 180.0) % 360.0 - 180.0
        error = degrees - turned
        if abs(error) <= tolerance and abs(_yaw_rate(observation)) < 0.1:
            break
        rate = float(
            np.copysign(min(mapper.max_turn_rate, np.sqrt(2.0 * accel * abs(error))), error)
        )
        if abs(error) <= tolerance:
            rate = 0.0
        observation = connection.step(student=Command(turn_rate=rate))
        if start is None or _yaw(observation) is None:
            turned += rate
    return observation, turned


def _scoring_fields(observation: Observation) -> dict[str, float | None]:
    """Truth and senses kept per tick for analysis only (never given to the brain)."""
    truth = observation.truth or {}
    target = cast(dict[str, Any], truth.get("target") or {})
    position = truth.get("position")
    feet = cast(list[float], position) if isinstance(position, list) else [None, None, None]
    pixels = target.get("visible_pixels")
    bumped = observation.senses.get("bumped")
    touch = observation.senses.get("touch")
    touching = (
        float(any(bool(value) for value in cast(dict[str, Any], touch).values()))
        if isinstance(touch, dict)
        else None
    )
    pitch = observation.senses.get("pitch")
    centre = truth.get("target_center")
    honey = cast(list[float], centre) if isinstance(centre, list) else [None, None, None]
    clearance = truth.get("clearance")
    walls = (
        cast(dict[str, Any], clearance).get("wall_blocks") if isinstance(clearance, dict) else None
    )
    rays = cast(list[float], walls) if isinstance(walls, list) else []
    ahead = float(rays[4]) if len(rays) == 9 else None
    return {
        "visible_pixels": float(pixels) if isinstance(pixels, int | float) else None,
        "bumped": float(bool(bumped)) if bumped is not None else None,
        "touch": touching,
        "wall_ahead_blocks": ahead,
        "x": feet[0],
        "y": feet[1],
        "z": feet[2],
        "yaw": float(truth["yaw"]) if isinstance(truth.get("yaw"), int | float) else None,
        "pitch": float(pitch) if isinstance(pitch, int | float) else None,
        "honey_x": honey[0],
        "honey_y": honey[1],
        "honey_z": honey[2],
    }


class VideoSink(Protocol):
    """Takes each driven frame and its trace row (see ``fly_brain.live.video``)."""

    def add(self, rgb: NDArray[np.uint8], status: Mapping[str, Any]) -> None: ...


def _teacher_command(observation: Observation) -> Command:
    """The live teacher's labelled command for this frame, as a command to execute."""
    label = observation.teacher_label
    if not isinstance(label, dict) or not isinstance(label.get("command"), dict):
        raise ValueError("following the teacher needs teacher labels (a privileged connection)")
    values = cast(dict[str, Any], label["command"])
    return Command(
        forward=float(values.get("forward", 0.0)),
        strafe=float(values.get("strafe", 0.0)),
        turn_rate=float(values.get("turn_rate", 0.0)),
        pitch_rate=float(values.get("pitch_rate", 0.0)),
        jump=bool(values.get("jump", False)),
    )


def _rgb(observation: Observation) -> NDArray[np.uint8]:
    return np.frombuffer(observation.rgb, dtype=np.uint8).reshape(
        observation.height, observation.width, 3
    )


def run_episode(
    connection: Connection,
    encoder: Encoder,
    agent: Agent,
    mapper: ActionMapper,
    *,
    scene: Any,
    seed: int,
    scene_index: int,
    capture: Any,
    max_steps: int = 200,
    reach_distance: float = 1.5,
    turn_before_deg: float = 0.0,
    recorder: DaggerRecorder | None = None,
    episode_id: str | None = None,
    reflex: AvoidanceReflex | None = None,
    teacher: str | None = None,
    video: VideoSink | None = None,
    target: Mapping[str, Any] | None = None,
    inputs: EpisodeInputs | None = None,
    follow_teacher: bool = False,
    policy: StepPolicy | None = None,
) -> EpisodeResult:
    """Drive one episode; success is the fly's eye within ``reach_distance`` blocks of the
    honey block with the honey in view (#52, ``live.reach``; the teacher's old rule was the
    feet within that distance of its centre horizontally).

    ``turn_before_deg`` first turns the body by that many degrees (positive right) at the
    server's turn-rate limit, so the brain starts facing away from the scene's viewpoint;
    the brain then starts fresh. Those ticks are not counted as steps.

    With a ``recorder`` (and a privileged connection), every tick the brain drives is kept for
    DAgger: what the brain saw, the truth and the teacher's label, as episode ``episode_id``.

    A ``reflex`` (ADR 0034) adjusts each command by the brain's predicted clearance, and
    ``teacher`` names the kind of teacher labelling a privileged episode ("reactive" to match
    reactive training data).

    A ``video`` gets each frame the brain drives on, with that tick's trace row. ``target``
    goes to the reset as is (``{"height_blocks": [1, 3]}`` raises the honey 1 to 3 blocks).
    ``inputs`` keeps each tick's port values and the agent's outputs, for ``trace-live``.
    With ``follow_teacher`` (a privileged connection), each tick executes the live teacher's
    labelled command instead of the agent's, to watch the teacher itself drive.
    A ``policy`` (ADR 0038) drives instead of the encoder and agent: it gets the frame, the
    senses and the privileged truth, and each trace row names the behaviour that answered.
    """
    if policy is not None and (recorder is not None or inputs is not None or reflex is not None):
        raise ValueError("a policy drives without DAgger recording, inputs or the reflex")
    if policy is None:
        # One path (ADR 0038): a trained model's encoder and agent become a policy.
        policy = EndToEndPolicy(encoder, agent, reflex=reflex, inputs=inputs, recorder=recorder)
    if recorder is not None and episode_id is None:
        raise ValueError("recording needs an episode_id")
    if max_steps < 1 or reach_distance <= 0:
        raise ValueError("an episode needs positive max_steps and reach_distance")
    if not abs(turn_before_deg) < 180.0:
        raise ValueError("turn_before_deg must lie within (-180, 180)")
    try:
        observation = connection.reset(
            scene,
            seed,
            capture,
            scene_index=scene_index,
            teacher=teacher,
            target=dict(target) if target is not None else None,
        )
    except ControlError as error:
        # Some scenes refuse a reset (for example no placeable first viewpoint): skip them.
        return EpisodeResult(
            scene, seed, scene_index, 0, False, None, f"RESET:{error.code}", None, None
        )
    turned = 0.0
    if turn_before_deg != 0.0:
        observation, turned = _turn_body(connection, observation, mapper, turn_before_deg)
    policy.reset()
    if recorder is not None:
        recorder.start(cast(str, episode_id), cast(str, episode_id).rsplit("-", 1)[0])
    distances: list[float] = []
    trace: list[dict[str, float | str | None]] = []
    reach_step: int | None = None
    failure: str | None = None
    steps = 0
    distance = _distance(observation)
    while True:
        if distance is not None:
            distances.append(distance)
        arrived, eye = _reach(observation, reach_distance)
        if arrived:
            reach_step = steps
            # Keep the tick that reaches, for scoring and the viewer.
            trace.append(
                {
                    "step": float(steps),
                    "distance": distance,
                    "eye_distance": eye,
                    "reached": 1.0,
                    **_scoring_fields(observation),
                }
            )
            break
        if steps >= max_steps:
            break
        started = time.perf_counter()
        truth = observation.truth
        output = policy.step(
            NavigationObservation(
                _rgb(observation),
                observation.senses,
                truth if isinstance(truth, dict) else None,
                observation.teacher_label,
            )
        )
        actions = output.actions
        encode_ms = float(getattr(policy, "last_encode_ms", 0.0))
        pitch = observation.senses.get("pitch")
        command = mapper.command(
            actions, pitch=float(pitch) if isinstance(pitch, int | float) else None
        )
        if follow_teacher:
            command = _teacher_command(observation)
        stepped = time.perf_counter()
        trace.append(
            {
                "step": float(steps),
                "distance": distance,
                "eye_distance": _reach(observation, reach_distance)[1],
                "yaw_error_deg": _yaw_error(observation),
                **_scoring_fields(observation),
                "presence": output.presence_probability,
                "bearing_deg": _bearing(output.direction),
                "elevation_deg": _elevation(output.direction),
                **_true_bearing(observation),
                "forward": command.forward,
                "turn_rate": command.turn_rate,
                "pitch_rate": command.pitch_rate,
                **(
                    {"behaviour": str(behaviour)}
                    if (behaviour := getattr(policy, "last_behaviour", None)) is not None
                    else {}
                ),
                "encode_ms": encode_ms,
                "agent_ms": 1000 * (stepped - started) - encode_ms,
            }
        )
        if video is not None:
            video.add(_rgb(observation), trace[-1])
        steps += 1
        try:
            observation = connection.step(student=command)
        except ControlError as error:
            failure = error.code
            break
        distance = _distance(observation)
    if recorder is not None:
        recorder.finish()
    return EpisodeResult(
        scene,
        seed,
        scene_index,
        steps,
        reach_step is not None,
        reach_step,
        failure,
        min(distances) if distances else None,
        distances[-1] if distances else None,
        trace,
        turned,
    )
