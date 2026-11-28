import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from fly_brain.live import ActionMapper, AgentStep
from fly_brain.live.episode import run_episode
from honey_factory_tools.control import Command, ControlError, Observation

MOTOR = {"max_turn_rate": 9.0, "max_pitch_rate": 6.0}
SENSES = {"yaw_rate": 0.0, "pitch": 44.0}


class FakeConnection:
    """Distance to the honey falls by 1 block per step while the student walks forward."""

    def __init__(self, distance: float, fail_at: int | None = None) -> None:
        self.settings = {"motor": MOTOR}
        self.distance = distance
        self.fail_at = fail_at
        self.commands: list[Command | None] = []
        self.yaw = 0.0
        self.resets: list[dict[str, Any]] = []
        self.visible_pixels = 100

    def _observation(self, index: int) -> Observation:
        # Feet at the origin; the honey's centre lies `distance` blocks ahead on the same floor.
        truth = {
            "position": [0.0, 65.0, 0.0],
            "yaw": self.yaw,
            "target": {
                "target_present": True,
                "distance_blocks": self.distance + 5.0,
                "visible_pixels": self.visible_pixels,
            },
            # A floor honey: its block stands on the floor the fly walks on (#52's rule).
            "target_center": [self.distance, 65.5, 0.0],
        }
        return Observation(index, 2, 1, dict(SENSES), bytes(6), truth=truth)

    def reset(
        self,
        scene: Any,
        seed: int,
        capture: Any,
        start: Any = None,
        scene_index: int = 0,
        teacher: str | None = None,
        target: dict[str, Any] | None = None,
    ) -> Observation:
        self.resets.append(
            {"scene": scene, "seed": seed, "scene_index": scene_index, "target": target}
        )
        return self._observation(0)

    def step(
        self,
        student: Command | None = None,
        teacher: Command | None = None,
        executed: str = "student",
    ) -> Observation:
        self.commands.append(student)
        if self.fail_at is not None and len(self.commands) == self.fail_at:
            raise ControlError("OUT_OF_ARENA", "left the arena")
        if student is not None:
            self.yaw += student.turn_rate
        if student is not None and student.forward > 0:
            self.distance -= 1.0
        return self._observation(len(self.commands))


class FakeEncoder:
    def __init__(self) -> None:
        self.frames: list[tuple[int, ...]] = []

    def encode(self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]) -> NDArray[np.float32]:
        self.frames.append(rgb.shape)
        return np.zeros(1, dtype=np.float32)


class FakeAgent:
    def __init__(self, forward: float) -> None:
        self.forward = forward
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def step(self, port_values: NDArray[np.float32]) -> AgentStep:
        return AgentStep(
            0.9, np.array([1.0, 0, 0], np.float32), np.array([self.forward, 2.0, 0.0], np.float32)
        )


def episode(
    connection: FakeConnection, agent: FakeAgent, encoder: FakeEncoder | None = None, **kw: Any
):
    return run_episode(
        connection,
        encoder or FakeEncoder(),
        agent,
        ActionMapper((0, 2, 3), MOTOR),
        scene={"preset": "level1"},
        seed=7,
        scene_index=1,
        capture={"mode": "PANORAMA_310", "width": 2, "height": 1},
        **kw,
    )


def test_an_episode_reaches_the_honey_and_stops() -> None:
    connection, agent, encoder = FakeConnection(4.0), FakeAgent(1.0), FakeEncoder()

    result = episode(connection, agent, encoder, max_steps=20, reach_distance=1.5)

    assert result.reached
    assert result.reach_step == 3
    assert result.steps == 3
    assert result.failure is None
    assert result.min_distance == 1.0
    assert agent.resets == 1
    assert connection.resets == [
        {"scene": {"preset": "level1"}, "seed": 7, "scene_index": 1, "target": None}
    ]
    assert encoder.frames[0] == (1, 2, 3)  # rgb bytes decoded to (height, width, 3)
    assert connection.commands[0] == Command(forward=1.0, turn_rate=2.0)


def test_an_episode_times_out_or_records_a_failure() -> None:
    timed_out = episode(FakeConnection(10.0), FakeAgent(0.0), max_steps=5)
    failed = episode(FakeConnection(10.0, fail_at=2), FakeAgent(1.0), max_steps=5)

    assert not timed_out.reached
    assert timed_out.steps == 5
    assert timed_out.failure is None
    assert timed_out.final_distance == 10.0
    assert failed.failure == "OUT_OF_ARENA"
    assert failed.steps == 2
    assert not failed.reached
    assert len(timed_out.trace) == 5
    assert set(timed_out.trace[0]) >= {"distance", "presence", "forward", "turn_rate"}


def test_scene_indexes_accept_lists_and_ranges() -> None:
    from fly_brain.cli.live import _scene_indexes  # pyright: ignore[reportPrivateUsage]

    assert _scene_indexes("0") == [0]
    assert _scene_indexes("1,3") == [1, 3]
    assert _scene_indexes("2-4") == [2, 3, 4]


def test_a_constant_agent_repeats_one_command_and_ignores_the_frame() -> None:
    from fly_brain.live.agent import ConstantAgent

    agent = ConstantAgent(np.array([0.66, 0.0, 0.0], dtype=np.float32))
    agent.reset()

    step = agent.step(np.zeros(5, dtype=np.float32))

    np.testing.assert_allclose(step.actions, [0.66, 0.0, 0.0])
    assert step.presence_probability == 0.0


def test_episodes_score_whether_each_turn_points_at_the_honey() -> None:
    # Feet at the origin facing +z (yaw 0); the honey lies along +x, which the teacher's
    # rule wrap(atan2(-dx, dz) - yaw) puts 90 degrees to the left (negative).
    right = episode(FakeConnection(10.0), FakeAgent(0.0), max_steps=3)

    assert right.trace[0]["yaw_error_deg"] == -90.0
    # The fake agent always turns right (+2), away from the honey.
    assert right.summary()["turn_toward_fraction"] == 0.0


def test_a_turned_start_spins_the_body_before_the_agent_drives() -> None:
    connection, agent = FakeConnection(10.0), FakeAgent(0.0)

    result = episode(connection, agent, max_steps=3, turn_before_deg=-45.0)

    turning = connection.commands[: len(connection.commands) - 3]
    assert turning
    assert all(c is not None and c.turn_rate <= 0.0 and c.forward == 0.0 for c in turning)
    assert all(abs(c.turn_rate) <= 9.0 for c in turning if c is not None)
    assert result.steps == 3
    assert abs(result.turned_deg + 45.0) <= 2.0


def test_turn_signs_are_fixed_per_scene_and_use_both_directions() -> None:
    from fly_brain.cli.live import _turn_sign  # pyright: ignore[reportPrivateUsage]

    signs = [_turn_sign(778, index) for index in range(20)]

    assert signs == [_turn_sign(778, index) for index in range(20)]
    assert set(signs) == {-1.0, 1.0}


def test_episodes_pass_the_sensed_head_pitch_to_the_neck_limit() -> None:
    connection = FakeConnection(10.0)
    result = run_episode(
        connection,
        FakeEncoder(),
        PitchingAgent(),
        ActionMapper((0, 2, 3), MOTOR, pitch_limits=(0.0, 45.0)),
        scene={"preset": "level1"},
        seed=7,
        scene_index=0,
        capture={},
        max_steps=1,
    )

    assert result.steps == 1
    assert connection.commands[0] is not None
    assert connection.commands[0].pitch_rate == 1.0  # sensed pitch 44: one degree left


class PitchingAgent(FakeAgent):
    def __init__(self) -> None:
        super().__init__(0.0)

    def step(self, port_values: NDArray[np.float32]) -> AgentStep:
        return AgentStep(0.5, np.zeros(3, np.float32), np.array([0.0, 0.0, 6.0], np.float32))


class PartsEncoder(FakeEncoder):
    def encode_parts(
        self, rgb: NDArray[np.uint8], senses: Mapping[str, Any]
    ) -> tuple[NDArray[np.float32], list[float]]:
        self.frames.append(rgb.shape)
        return np.array([7.0], np.float32), [0.0] * 14

    def compose(self, ports: NDArray[np.float32], motion: list[float]) -> NDArray[np.float32]:
        return ports


class LabellingConnection(FakeConnection):
    def _observation(self, index: int) -> Observation:
        observation = super()._observation(index)
        label = {"command": {"forward": 1.0, "turn_rate": float(index)}, "mode": "track"}
        return Observation(
            observation.index,
            observation.width,
            observation.height,
            observation.senses,
            observation.rgb,
            truth=observation.truth,
            teacher_label=label,
        )


def test_an_episode_can_record_dagger_data_for_the_ticks_the_brain_drives() -> None:
    from fly_brain.live.dagger import DaggerRecorder

    recorder = DaggerRecorder(sensory_manifest={"kind": "x"}, source="test")
    encoder = PartsEncoder()
    result = run_episode(
        LabellingConnection(10.0),
        encoder,
        FakeAgent(1.0),
        ActionMapper((0, 2, 3), MOTOR),
        scene={"preset": "level1"},
        seed=7,
        scene_index=2,
        capture={},
        max_steps=3,
        recorder=recorder,
        episode_id="dagger-r1-s7-2",
    )

    data = recorder.dataset()
    assert result.steps == 3
    assert len(encoder.frames) == 3  # each frame is sampled once
    assert data.clip_ids == ("dagger-r1-s7-2",)
    # Audit 1: each observation's own label (decided on it) is its row's target.
    assert data.teacher_action_mask.tolist() == [True, True, True]
    np.testing.assert_allclose(data.teacher_actions[:, 2], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(data.sensory_features[:, 0], 7.0)


def test_traces_keep_truth_and_senses_for_analysis() -> None:
    result = episode(FakeConnection(10.0), FakeAgent(0.0), max_steps=1)

    row = result.trace[0]
    assert row["x"] == 0.0
    assert row["yaw"] == 0.0
    assert "visible_pixels" in row
    assert "bumped" in row
    # Head pitch, feet height and the honey's centre, for viewers and the looking-down check.
    assert row["pitch"] == 44.0
    assert row["y"] == 65.0
    assert (row["honey_x"], row["honey_y"], row["honey_z"]) == (10.0, 65.5, 0.0)


class RefusingConnection(FakeConnection):
    def reset(
        self,
        scene: Any,
        seed: int,
        capture: Any,
        start: Any = None,
        scene_index: int = 0,
        teacher: str | None = None,
        target: dict[str, Any] | None = None,
    ) -> Observation:
        raise ControlError("INVALID_REQUEST", "the scene has no placeable first viewpoint")


def test_a_refused_reset_skips_the_episode_instead_of_ending_the_run() -> None:
    result = episode(RefusingConnection(10.0), FakeAgent(1.0), max_steps=3)

    assert result.failure == "RESET:INVALID_REQUEST"
    assert result.steps == 0
    assert not result.reached


class TouchingConnection(FakeConnection):
    """Touches a wall in front on every other tick and reports clearance ahead in truth."""

    def _observation(self, index: int) -> Observation:
        observation = super()._observation(index)
        senses = {
            **observation.senses,
            "touch": {"left": False, "front": index % 2 == 1, "right": False},
        }
        truth = {
            **(observation.truth or {}),
            "clearance": {
                "wall_blocks": [6.0] * 4 + [3.0 - 0.5 * index] + [6.0] * 4,
                "drop_blocks": [6.0] * 9,
            },
        }
        return Observation(index, 2, 1, senses, observation.rgb, truth=truth)


def test_episode_counts_touch_ticks() -> None:
    result = episode(TouchingConnection(10.0), FakeAgent(0.0), max_steps=4)

    summary = result.summary()
    assert summary["touch_ticks"] == 2
    assert summary["min_wall_ahead_blocks"] == pytest.approx(1.5)


def test_live_runs_start_turned_90_degrees_by_default() -> None:
    """The standard live evaluation turns the body 90 degrees before the brain drives, so a
    blind walker gets no free run at honey ahead of the viewpoint; 0 restores the old start."""
    from fly_brain.cli.parser import build_parser  # pyright: ignore[reportPrivateUsage]

    required = ["run-live", "--seed", "778", "--out-dir", "o", "--run-dir", "r"]
    required += ["--layout-cache", "l"]
    required += ["--connectome-root", "c", "--matrix-cache", "m"]
    assert build_parser().parse_args(required).turn_before_deg == 90.0
    assert build_parser().parse_args([*required, "--turn-before-deg", "0"]).turn_before_deg == 0.0


class FakeVideo:
    def __init__(self) -> None:
        self.frames: list[tuple[tuple[int, ...], dict[str, Any]]] = []

    def add(self, rgb: NDArray[np.uint8], status: Mapping[str, Any]) -> None:
        self.frames.append((rgb.shape, dict(status)))


def test_an_episode_hands_each_driven_frame_and_its_tick_to_a_video() -> None:
    video = FakeVideo()

    result = episode(FakeConnection(10.0), FakeAgent(1.0), max_steps=4, video=video)

    assert len(video.frames) == result.steps == 4
    assert video.frames[0][0] == (1, 2, 3)
    assert video.frames[1][1]["forward"] == result.trace[1]["forward"]


def test_an_episode_can_raise_the_honey_and_the_cli_reads_a_height_range() -> None:
    from fly_brain.cli.live import _target_height  # pyright: ignore[reportPrivateUsage]

    connection = FakeConnection(10.0)
    episode(connection, FakeAgent(1.0), max_steps=1, target={"height_blocks": [1, 3]})
    episode(connection, FakeAgent(1.0), max_steps=1)
    assert connection.resets[0]["target"] == {"height_blocks": [1, 3]}
    assert connection.resets[1]["target"] is None
    assert _target_height("1-3") == {"height_blocks": [1, 3]}
    assert _target_height("2") == {"height_blocks": 2}
    assert _target_height("0") is None


def test_an_episode_keeps_the_brains_inputs_and_outputs_for_a_later_trace(tmp_path: Any) -> None:
    from fly_brain.live.inputs import EpisodeInputs

    inputs = EpisodeInputs()
    result = episode(FakeConnection(10.0), FakeAgent(1.0), max_steps=3, inputs=inputs)
    path = inputs.save(tmp_path / "e.npz", {"seed": 7, "scene_index": 1})

    assert path is not None
    saved = np.load(path)
    assert saved["port_values"].shape == (result.steps, 1)
    assert saved["actions"].shape == (result.steps, 3)
    assert saved["presence_prob"][0] == pytest.approx(0.9)
    assert json.loads(str(saved["header"]))["episode"] == {"seed": 7, "scene_index": 1}
    assert EpisodeInputs().save(tmp_path / "none.npz", {}) is None


def test_trace_rows_become_per_step_columns_for_a_live_trace() -> None:
    from fly_brain.live.inputs import trace_columns

    rows: list[dict[str, Any]] = [
        {"step": 0.0, "x": 1.0, "pitch": 40.0, "bumped": None, "visible_pixels": 0.0},
        {"step": 1.0, "x": 2.0, "pitch": 30.0, "bumped": 1.0, "visible_pixels": 12.0},
    ]
    columns = trace_columns(rows)

    assert columns["live_x"].tolist() == [1.0, 2.0]
    assert columns["live_pitch"].tolist() == [40.0, 30.0]
    assert np.isnan(columns["live_bumped"][0])
    assert columns["visible"].tolist() == [False, True]
    assert "live_step" not in columns


def test_trace_live_takes_its_caches_from_the_recorded_inputs_unless_given() -> None:
    from pathlib import Path

    from fly_brain.cli.parser import build_parser  # pyright: ignore[reportPrivateUsage]
    from fly_brain.cli.traces import _trace_live_sources  # pyright: ignore[reportPrivateUsage]

    header = {"episode": {"run_dir": "/r", "layout_cache": "/l.npz", "connectome_root": "/c"}}
    bare = build_parser().parse_args(["trace-live", "out"])
    assert _trace_live_sources(bare, header) == (Path("/r"), Path("/l.npz"), Path("/c"))
    given = build_parser().parse_args(["trace-live", "out", "--layout-cache", "/x.npz"])
    assert _trace_live_sources(given, header)[1] == Path("/x.npz")
    # Audit 14: without a recorded layout cache the default layout is used.
    assert (
        _trace_live_sources(bare, {"episode": {"run_dir": "/r", "connectome_root": "/c"}})[1]
        is None
    )
    with pytest.raises(ValueError, match="connectome"):
        _trace_live_sources(bare, {"episode": {"run_dir": "/r"}})


def test_the_teacher_can_drive_an_episode_with_its_own_labelled_commands() -> None:
    connection = LabellingConnection(10.0)

    result = episode(connection, FakeAgent(0.0), max_steps=3, follow_teacher=True)

    # Each tick executes the label that came with the frame (the brain would stand still).
    assert [c.turn_rate for c in connection.commands if c is not None] == [0.0, 1.0, 2.0]
    assert all(c is not None and c.forward == 1.0 for c in connection.commands)
    assert result.trace[1]["turn_rate"] == 1.0


def test_following_the_teacher_needs_its_labels() -> None:
    with pytest.raises(ValueError, match="teacher"):
        episode(FakeConnection(10.0), FakeAgent(0.0), max_steps=2, follow_teacher=True)


def test_a_policy_drives_the_episode_from_the_full_observation_instead_of_the_agent() -> None:
    from fly_brain.navigation.types import Observation as NavObservation

    class Steady:
        """Sees the truth, walks straight, and reports which behaviour answered."""

        def __init__(self) -> None:
            self.seen: list[NavObservation] = []
            self.resets = 0
            self.last_behaviour = "approach"

        def reset(self) -> None:
            self.resets += 1

        def step(self, observation: NavObservation) -> AgentStep:
            self.seen.append(observation)
            return AgentStep(
                1.0, np.array([1.0, 0.0, 0.0], np.float32), np.array([1.0, 0.0, 0.0], np.float32)
            )

    connection, agent, policy = FakeConnection(4.0), FakeAgent(1.0), Steady()

    result = episode(connection, agent, max_steps=20, reach_distance=1.5, policy=policy)

    assert result.reached
    assert policy.resets == 1
    assert agent.resets == 0  # the agent is not used
    assert policy.seen[0].truth is not None  # the oracle needs the privileged truth
    assert policy.seen[0].frame.shape == (1, 2, 3)
    assert connection.commands[0] == Command(forward=1.0, turn_rate=0.0)
    assert result.trace[0]["behaviour"] == "approach"


def test_reaching_needs_the_eye_near_the_honey_and_the_honey_in_view() -> None:
    hidden = FakeConnection(4.0)
    hidden.visible_pixels = 0
    result = episode(hidden, FakeAgent(1.0), max_steps=6, reach_distance=1.5)
    assert not result.reached  # walked right up to it, but never saw it: a wall between

    seen = FakeConnection(4.0)
    result = episode(seen, FakeAgent(1.0), max_steps=6, reach_distance=1.5)
    assert result.reached
    final = result.trace[-1]
    assert final["reached"] == 1.0  # the tick that reaches is kept
    assert final["eye_distance"] is not None
    assert float(final["eye_distance"]) <= 1.5


def test_traces_record_the_bearing_perception_reported() -> None:
    """Perception diagnostics compare the reported honey bearing with the truth each tick."""
    result = episode(FakeConnection(8.0), FakeAgent(0.0), max_steps=2, reach_distance=1.5)
    row = result.trace[0]
    assert "bearing_deg" in row
    assert row["bearing_deg"] is not None
    assert -180.0 <= float(row["bearing_deg"]) <= 180.0


def test_traces_record_azimuth_and_elevation_reported_and_true() -> None:
    """Endgame E1d: the standard metrics score elevation as well as azimuth."""
    result = episode(FakeConnection(8.0), FakeAgent(0.0), max_steps=2, reach_distance=1.5)
    row = result.trace[0]
    assert row["elevation_deg"] == pytest.approx(0.0)  # FakeAgent reports (1, 0, 0)
    assert row["true_azimuth_deg"] is not None
    assert row["true_elevation_deg"] is not None
    # The honey's centre is level with the feet plus 0.5; the eye is 1.62 up: below the eye.
    assert float(row["true_elevation_deg"]) < 0.0
