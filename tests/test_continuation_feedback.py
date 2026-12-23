"""Synthetic observations for late RGB feedback and release during a step."""

from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from continuation import bridge, delivery, landmark, pedal
from s2b.experience import carry, recover
from s2b.experience.coupling import at
from s2b.experience.hardware import frame
from s2b.locoman.motion import Path
from s2b.onboard.body import robot


@pytest.mark.parametrize("color", [(240, 30, 0), (44, 200, 12), (33, 8, 164)])
def test_unique_chromatic_landmark_from_above(color):
    f = {"center": [0.0, 0.0, 0.52], "support": 0.40, "height": 0.24, "width": 0.06}
    K = np.array([[310.0, 0.0, 119.5], [0.0, 310.0, 89.5], [0.0, 0.0, 1.0]])
    o = np.array([0.0, 0.0, 1.26])
    axes = np.diag([1.0, -1.0, -1.0])
    image = np.zeros((180, 240, 3), np.uint8)

    def locate():
        return landmark.locate(image, K, o, axes, f)

    assert locate() is None
    cv2.circle(image, (143, 103), 9, color, -1)
    first = locate()
    assert first is not None
    np.testing.assert_allclose(first[0], [0.048, -0.028, 0.52], atol=1.0e-8)
    assert landmark.agreed(first, None) is None
    assert landmark.agreed(first, (first[0] + [0.03, 0.0, 0.0], first[1])) is None
    assert landmark.agreed(first, (first[0], (first[1] + 33) % 180)) is None
    np.testing.assert_allclose(landmark.agreed((first[0], 179), (first[0], 2)), first[0])
    cv2.circle(image, (85, 77), 8, color, -1)
    assert locate() is None


def test_conservative_arc_and_changed_grip_preserve_history():
    f = {
        "center": [0.69, -0.14, 0.89],
        "support": 0.765,
        "width": 0.063,
        "height": 0.25,
        "angle": -0.12,
        "goal": [0.35, -0.62, 0.51],
        "role": "drop",
        "reach_class": "hand",
    }
    k = {"portable": True, "arc": 48.0, "settle": 0.51}
    cmd = carry.make(f, k)
    p = recover.Recovery(cmd, f, k, {})
    i = at(cmd, "preshape")
    od = SimpleNamespace(poses=cmd.ref[i].copy())
    before = deepcopy(cmd)
    assert landmark.prepare(cmd, i, p, od, None) is None
    fix = p.target + [0.026, -0.045, 0]
    assert landmark.prepare(cmd, i, p, od, fix)
    j = at(cmd, "inspect")
    np.testing.assert_array_equal(before.ref[: i + 1], cmd.ref[: i + 1])
    np.testing.assert_array_equal(before.ref[at(cmd, "surround") :], cmd.ref[at(cmd, "surround") :])
    at_check = deepcopy(cmd)
    od.poses = cmd.ref[j].copy()
    assert landmark.aim(cmd, j, p, od, cmd.fingers[j] + 0.31) is None
    assert landmark.aim(cmd, j, p, od, cmd.fingers[j])
    np.testing.assert_array_equal(p.target, fix)
    np.testing.assert_array_equal(at_check.ref[: j + 1], cmd.ref[: j + 1])
    np.testing.assert_array_equal(before.ref[:, 4:], cmd.ref[:, 4:])
    np.testing.assert_array_equal(before.fingers, cmd.fingers)
    np.testing.assert_allclose(
        before.ref[at(cmd, "transport") :], cmd.ref[at(cmd, "transport") :], atol=1.0e-14
    )


@pytest.mark.parametrize("yaw", [-1.50, 0.0, 1.17])
def test_edge_change_is_measured_in_the_receiver_frame(yaw):
    u, _ = frame(yaw)
    c = np.array([0.62, -0.31, 0.0])
    face = {"center": c + 0.18 * u + [0.0, 0.0, 0.5], "depth": 0.30, "angle": yaw}
    pad = {"center": c, "width": 0.115, "depth": 0.06}
    obs = [0.038, 0.002, 0.123]
    for rows in (
        [None, obs],
        [obs, [0.087, -0.01, 0.136]],
        [[0.038, 0.075, 0.102]] * 2,
        [[0.04, 0.0, np.nan]] * 3,
    ):
        assert pedal.toe_target(face, pad, rows) is None
    adjusted, row = pedal.toe_target(face, pad, [obs, None, obs])
    np.testing.assert_allclose(adjusted, c + 0.022 * u)
    assert row["views"] == 2


@pytest.mark.parametrize("h", [0, 1])
def test_swept_volume_and_release_during_pressure(h):
    path = Path(robot())
    path.walk("approach_pad", [0.59, 0.09, 15], steps=6, lead=("left", "right")[h])
    path.wait("observe", 1.0)
    cmd = path.finish()
    cmd.fingers[:] = 0.96
    p = SimpleNamespace(
        s=1 - 2 * h, h=h, f={"width": 0.061, "height": 0.22}, offset=lambda: np.r_[0.14, 0.0, 0.0]
    )
    face = {"center": [0.8, 0.2, 0.49], "depth": 0.28, "width": 0.30, "angle": 0.0}
    pad = {"center": [0.61, 0.2, 0.0], "depth": 0.055}
    frame = bridge.Frame(np.zeros(3), 0)
    takeoff, _, foot = pedal.correction_clock(cmd, 0, frame, pad, p)
    shots = pedal.witness_clock(cmd, takeoff, foot)
    assert takeoff < min(shots) < max(shots) < at(cmd, "approach_pad")
    before = deepcopy(cmd)
    assert not delivery.hover(cmd, 0, takeoff, dict(face, width=0.15), pad, p)
    assert not delivery.hover(cmd, 0, takeoff, dict(face, depth=0.61), pad, p)
    np.testing.assert_array_equal(before.ref, cmd.ref)
    row = delivery.hover(cmd, 0, takeoff, face, pad, p)
    assert row and row["height_m"] > sum([face["center"][2], face["depth"], 0.5 * p.f["height"]])
    np.testing.assert_array_equal(before.ref[: row["begin"] + 1], cmd.ref[: row["begin"] + 1])
    np.testing.assert_array_equal(before.ref[:, 4:], cmd.ref[:, 4:])
    np.testing.assert_array_equal(before.fingers, cmd.fingers)
    measured = cmd.ref[-1].copy()
    measured[2 + h] = [0.66, 0.20, 0.94, 1.0, 0.0, 0.0, 0.0]
    assert delivery.ready_to_drop(measured, face, p)[0]
    for change in ([0.13, 0.0, 0.0], [0.0, -0.18, 0.0], [0.0, 0.0, -0.16]):
        shifted = measured.copy()
        shifted[2 + h, :3] += change
        assert not delivery.ready_to_drop(shifted, face, p)[0]
    j = sorted(shots)[3]
    original = deepcopy(cmd)
    delivery.release_during_step(cmd, j, p)
    np.testing.assert_array_equal(cmd.ref, original.ref)
    np.testing.assert_array_equal(cmd.fingers[: j + 1], original.fingers[: j + 1])
    digits = cmd.fingers[j + 1 :].reshape(-1, 2, 6)
    assert np.max(digits[:, h, 2:]) < 0.04
    assert np.min(digits[:, 1 - h]) > 0.9
