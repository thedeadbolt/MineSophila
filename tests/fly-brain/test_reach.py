"""#52: 'reached' means the fly's eye within reach of the honey block, with the honey in view."""

import pytest

from fly_brain.live.reach import eye_distance, reached

FEET = (10.0, 64.0, 10.0)


def test_next_to_a_floor_honey_counts() -> None:
    honey = (11.5, 64.5, 10.0)  # block centre, one block east, on the floor
    assert eye_distance(FEET, honey) == pytest.approx((1.0 + 0.62**2) ** 0.5)  # 1.18
    assert reached(FEET, honey, visible_pixels=500)


def test_a_honey_out_of_view_does_not_count_however_close() -> None:
    assert not reached(FEET, (11.5, 64.5, 10.0), visible_pixels=0)


def test_at_the_column_of_a_raised_honey_looking_at_it_counts() -> None:
    honey = (11.5, 66.5, 10.0)  # two blocks up; the eye is at 65.62, level with its bottom
    assert reached(FEET, honey, visible_pixels=300)


def test_the_old_horizontal_rule_cases_that_no_longer_count() -> None:
    # Horizontally 1.45 blocks from the centre, but the honey is 4 blocks up.
    assert not reached(FEET, (11.45, 68.5, 10.0), visible_pixels=300)
    # 15 blocks away: never.
    assert not reached(FEET, (25.0, 64.5, 10.0), visible_pixels=300)


def test_the_reach_is_measured_to_the_nearest_point_of_the_block() -> None:
    honey = (12.0, 65.6, 10.0)  # eye level; the near face is 1.5 blocks away
    assert eye_distance(FEET, honey) == pytest.approx(1.5, abs=1e-6)
    assert reached(FEET, honey, visible_pixels=10, reach_blocks=1.5)
    assert not reached(FEET, honey, visible_pixels=10, reach_blocks=1.4)


def test_the_honey_bearing_matches_the_mods_clip_labels() -> None:
    from fly_brain.live.reach import honey_bearing

    # ClipLabels.bearing: at yaw 0 the fly faces +z and its right is -x; elevation is from
    # the eye (1.62 blocks up) to the honey centre, above the horizon.
    feet = (0.0, 64.0, 0.0)
    assert honey_bearing(feet, 0.0, (0.0, 65.62, 5.0)) == pytest.approx((0.0, 0.0, 5.0))
    azimuth, elevation, _ = honey_bearing(feet, 0.0, (-3.0, 65.62, 0.0))
    assert azimuth == pytest.approx(90.0)  # -x is to the right
    assert elevation == pytest.approx(0.0)
    azimuth, elevation, distance = honey_bearing(feet, 90.0, (-4.0, 68.62, 0.0))
    assert azimuth == pytest.approx(0.0)  # yaw 90 faces -x
    assert elevation == pytest.approx(36.87, abs=0.01)
    assert distance == pytest.approx(5.0)
