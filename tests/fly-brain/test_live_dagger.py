from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fly_brain.datasets import CachedClipDataset
from fly_brain.datasets.clips import OBSERVATION_ALIGNMENT
from fly_brain.live.dagger import DaggerRecorder, merge_clip_caches, truth_targets

MANIFEST = {"kind": "connectome_port_values", "width": 2, "input_map_sha256": "ab"}


def truth(yaw: float, visible: int = 10) -> dict[str, Any]:
    return {
        "position": [0.0, 64.0, 0.0],
        "yaw": yaw,
        "target": {"target_present": True, "visible_pixels": visible},
        "target_center": [0.0, 64.0 + 1.62, 5.0],  # straight ahead of yaw 0 (+z), at eye height
    }


def test_truth_targets_follow_the_clip_labels_bearing() -> None:
    ahead = truth_targets(truth(0.0))
    right = truth_targets(truth(-90.0))

    assert ahead.presence == 1.0
    assert ahead.visible
    np.testing.assert_allclose(ahead.direction, [1.0, 0.0, 0.0], atol=1e-6)
    # ClipLabels.bearing: right = -cos(yaw) dx - sin(yaw) dz; at yaw -90 that is +dz: right.
    np.testing.assert_allclose(right.direction, [0.0, 1.0, 0.0], atol=1e-6)
    assert not truth_targets(truth(0.0, visible=0)).visible
    absent = truth_targets(
        {
            "position": [0, 0, 0],
            "yaw": 0.0,
            "target": {"target_present": False, "visible_pixels": 0},
            "target_center": None,
        }
    )
    assert absent.presence == 0.0
    np.testing.assert_allclose(absent.direction, [0.0, 0.0, 0.0])


def label(turn: float) -> dict[str, Any]:
    return {
        "command": {
            "forward": 1.0,
            "strafe": 0.0,
            "turn_rate": turn,
            "pitch_rate": 0.0,
            "jump": False,
            "delay_ticks": 0,
        },
        "mode": "track",
    }


def test_recorder_pairs_each_frame_with_the_label_decided_from_it(tmp_path: Path) -> None:
    # Audit 1: live, the teacher decides from the frame the brain sees, so a row's target is
    # the label returned with that row's observation.
    recorder = DaggerRecorder(sensory_manifest=MANIFEST, source="test")
    recorder.start("dagger-r1-s7-0", "dagger-s7-0")
    for index, turn in enumerate([1.0, 2.0, None]):
        recorder.add(
            ports=np.full(2, index, dtype=np.float32),
            motion=[float(index)] * 14,
            truth=truth(0.0),
            teacher_label=None if turn is None else label(turn),
        )
    recorder.finish()
    path = recorder.save(tmp_path / "dagger.fly-brain.npz")

    cached = CachedClipDataset.load(path)
    assert cached.clip_ids == ("dagger-r1-s7-0",)
    assert cached.splits == ("train",)
    assert cached.teacher_action_mask.tolist() == [True, True, False]
    np.testing.assert_allclose(cached.teacher_actions[:2, 2], [1.0, 2.0])
    np.testing.assert_allclose(cached.sensory_features[:, 0], [0.0, 1.0, 2.0])
    assert cached.metadata["sensory_features"] == MANIFEST
    assert cached.action_alignment == OBSERVATION_ALIGNMENT


def test_merging_clip_caches_appends_clips_and_checks_their_inputs(tmp_path: Path) -> None:
    paths: list[Path] = []
    for name in ("a", "b"):
        recorder = DaggerRecorder(sensory_manifest=MANIFEST, source=name)
        recorder.start(f"{name}-clip", f"{name}-scene")
        for _ in range(2):
            recorder.add(np.zeros(2, np.float32), [0.0] * 14, truth(0.0), label(0.0))
        recorder.finish()
        paths.append(recorder.save(tmp_path / f"{name}.fly-brain.npz"))

    merged = merge_clip_caches([CachedClipDataset.load(p) for p in paths])

    assert merged.clip_ids == ("a-clip", "b-clip")
    assert merged.offsets.tolist() == [0, 2, 4]
    other = DaggerRecorder(sensory_manifest={**MANIFEST, "input_map_sha256": "cd"}, source="c")
    other.start("c-clip", "c-scene")
    other.add(np.zeros(2, np.float32), [0.0] * 14, truth(0.0), label(0.0))
    other.finish()
    with pytest.raises(ValueError, match="sensory"):
        merge_clip_caches([merged, CachedClipDataset.load(other.save(tmp_path / "c.npz"))])


def clearance(ahead: float) -> dict[str, Any]:
    return {"wall_blocks": [6.0] * 4 + [ahead] + [6.0] * 4, "drop_blocks": [6.0] * 9}


def test_the_recorder_keeps_live_clearance_labels(tmp_path: Path) -> None:
    recorder = DaggerRecorder(sensory_manifest=MANIFEST, source="test")
    recorder.start("dagger-r1-s7-0", "dagger-s7-0")
    recorder.add(
        np.zeros(2, np.float32), [0.0] * 17, {**truth(0.0), "clearance": clearance(2.0)}, label(0.0)
    )
    recorder.add(np.zeros(2, np.float32), [0.0] * 17, truth(0.0), label(0.0))
    recorder.finish()

    cached = CachedClipDataset.load(recorder.save(tmp_path / "dagger.fly-brain.npz"))

    assert cached.clearance_mask.tolist() == [True, False]
    assert cached.clearance[0, 4] == pytest.approx(2.0)


def test_merging_keeps_every_clips_clearance_labels(tmp_path: Path) -> None:
    caches: list[CachedClipDataset] = []
    for name, ahead in (("a", 1.0), ("b", None)):
        recorder = DaggerRecorder(sensory_manifest=MANIFEST, source=name)
        recorder.start(f"{name}-clip", f"{name}-scene")
        live = truth(0.0) if ahead is None else {**truth(0.0), "clearance": clearance(ahead)}
        recorder.add(np.zeros(2, np.float32), [0.0] * 17, live, label(0.0))
        recorder.finish()
        caches.append(CachedClipDataset.load(recorder.save(tmp_path / f"{name}.npz")))

    merged = merge_clip_caches(caches)

    assert merged.clearance_mask.tolist() == [True, False]
    assert merged.clearance[0, 4] == pytest.approx(1.0)


def test_recorded_frames_keep_the_honeys_distance_through_a_merge(tmp_path: Path) -> None:
    # Dataset bias 6: DAgger frames carry the distance too, NaN without honey.
    recorder = DaggerRecorder(sensory_manifest=MANIFEST, source="test")
    recorder.start("dagger-r1-s1-0", "dagger-r1-s1")
    near = truth(0.0)
    near["target"]["distance_blocks"] = 4.5
    recorder.add(np.zeros(2, np.float32), [0.0] * 17, near, label(0.0))
    absent = {
        "position": [0, 0, 0],
        "yaw": 0.0,
        "target": {"target_present": False, "visible_pixels": 0},
    }
    recorder.add(np.zeros(2, np.float32), [0.0] * 17, absent, label(0.0))
    recorder.finish()
    recorded = recorder.dataset()

    assert recorded.distance[0] == pytest.approx(4.5)
    assert np.isnan(recorded.distance[1])
    merged = merge_clip_caches([recorded, recorded])
    assert merged.distance.shape == (4,)
    assert merged.distance[2] == pytest.approx(4.5)


def test_merging_refuses_caches_with_different_action_alignments(tmp_path: Path) -> None:
    recorder = DaggerRecorder(sensory_manifest=MANIFEST, source="a")
    recorder.start("a-clip", "a-scene")
    recorder.add(np.zeros(2, np.float32), [0.0] * 14, truth(0.0), label(0.0))
    recorder.finish()
    live = recorder.dataset()
    legacy = replace(
        live, metadata={k: v for k, v in live.metadata.items() if k != "action_alignment"}
    )

    with pytest.raises(ValueError, match="alignment"):
        merge_clip_caches([live, legacy])
