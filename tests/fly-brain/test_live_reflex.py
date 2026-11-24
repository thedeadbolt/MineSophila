import numpy as np
import pytest

from fly_brain.live.reflex import AvoidanceReflex

MAX_TURN = 9.0


def nearness(walls: list[float], drops: float = 6.0) -> np.ndarray:
    """Predicted nearness (18,) from wall distances (9 rays) and one drop distance for all."""
    blocks = np.array([*walls, *[drops] * 9], dtype=np.float32)
    return (1.0 - np.minimum(blocks, 6.0) / 6.0).astype(np.float32)


def reflex() -> AvoidanceReflex:
    return AvoidanceReflex(max_turn_rate=MAX_TURN)


def test_reflex_leaves_an_open_view_alone() -> None:
    actions = np.array([1.0, 2.0, 0.0], dtype=np.float32)

    out = reflex().apply(actions, nearness([6.0] * 9))

    np.testing.assert_allclose(out, actions)


def test_reflex_stops_forward_into_a_predicted_wall() -> None:
    walls = [6.0] * 9
    walls[3] = walls[4] = walls[5] = 0.3
    actions = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    out = reflex().apply(actions, nearness(walls))

    assert out[0] == pytest.approx(0.15)
    assert out[1] != 0.0


def test_reflex_turns_to_the_free_side() -> None:
    walls = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 6.0, 6.0, 6.0]  # free only to the right
    actions = np.array([1.0, -1.0, 0.0], dtype=np.float32)

    out = reflex().apply(actions, nearness(walls))

    assert out[1] > 0.0


def test_reflex_keeps_its_side_at_a_dead_end() -> None:
    blocked = nearness([0.2] * 9)
    r = reflex()

    first = r.apply(np.array([1.0, 0.5, 0.0], dtype=np.float32), blocked)
    second = r.apply(np.array([1.0, -0.5, 0.0], dtype=np.float32), blocked)

    assert first[0] == 0.0
    assert abs(first[1]) == MAX_TURN
    assert np.sign(second[1]) == np.sign(first[1])


def test_reflex_turns_by_the_free_rays_offset_not_more_and_not_reversed() -> None:
    sharp = [6.0] * 9
    sharp[8] = 0.3  # 80 degrees right blocked; 60 degrees right free
    out = reflex().apply(np.array([1.0, 8.0, 0.0], dtype=np.float32), nearness(sharp))
    assert out[1] == pytest.approx(MAX_TURN * 60 / 80)

    left = [6.0] * 9
    left[1] = left[2] = left[3] = 0.3  # -60 to -20 blocked; straight ahead free
    out = reflex().apply(np.array([1.0, -4.0, 0.0], dtype=np.float32), nearness(left))
    assert out[1] == pytest.approx(0.0)
