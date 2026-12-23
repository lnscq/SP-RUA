"""An observation proposal may never be treated as proof of contact."""

import numpy as np
import pytest

from scripts.continuation_gestures import proposals, schedule


def signals():
    n = 160
    points = np.zeros((n, 2, 3))
    points[:, :, 0] = 0.32
    points[:, :, 2] = 0.6
    rise = 0.26 * np.clip((np.arange(n) - 50) / 40, 0, 1)
    points[:, 1, 2] += rise
    pelvis = np.zeros((n, 3))
    fingers = np.zeros((n, 12))
    return points, pelvis, fingers, rise


def test_candidate_tick_and_mirrored_side():
    hands, pelvis, fingers, _ = signals()
    picks = proposals(hands, pelvis, fingers)
    assert len(picks) == 1
    strength, start, finish, side = picks[0]
    assert strength > 0.20 and side == 1 and start < 70 < finish
    assert proposals(hands[:, ::-1], pelvis, fingers) == [(strength, start, finish, 0)]
    fingers[:, 8:] = 0.90
    assert not proposals(hands, pelvis, fingers)


def test_standing_up_or_tucking_a_hand_is_not_a_reach():
    hands, pelvis, fingers, rise = signals()
    pelvis[:, 2] = rise
    assert not proposals(hands, pelvis, fingers)
    pelvis[:, 2] = 0
    hands[:, :, 0] = 0.05
    assert not proposals(hands, pelvis, fingers)
    with pytest.raises(ValueError):
        proposals(hands, pelvis, fingers[:-1])
    hands[50, 1] = np.nan
    with pytest.raises(ValueError):
        proposals(hands, pelvis, fingers)


def test_retiming_accounts_for_inserted_settle_and_release():
    ref = np.arange(4 * 6 * 7).reshape(4, 6, 7)
    stretched = np.repeat(ref, [1, 99, 1, 75], axis=0)
    np.testing.assert_array_equal(schedule(ref, stretched), [0, 1, 100, 101])
    with pytest.raises(ValueError):
        schedule(ref, stretched[:5])
    stretched[50] = 0
    with pytest.raises(ValueError):
        schedule(ref, stretched)
    with pytest.raises(ValueError):
        schedule(ref[[0, 0, 1]], ref[[0, 0, 1]])
