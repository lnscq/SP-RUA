"""Sensor-only local continuation and prefix invariants."""

from collections import deque
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from continuation import bridge, contact
from continuation.supervisor import AdaptiveSupervisor
from s2b.experience.coupling import at
from s2b.experience.policy import Runner
from s2b.locoman.motion import Path
from s2b.model import DT
from s2b.onboard.body import robot
from s2b.onboard.reflect import read
from s2b.onboard.vision import project
from s2b.rua.episode import scan_cmd
from s2b.subgoal.motion import dwell
from scripts.subgoal_report import check_observation


def fixture():
    r = robot()
    old = deepcopy(scan_cmd()[0])
    frame = bridge.Frame(np.array([0.26, -0.20, 0]), 0.48)
    old.ref = frame.poses(old.ref)
    i = len(old.ref) - 1
    old.fingers[i] = 0.2
    old.hold[i] = 0.7
    old.ref[i, 2, :3] += [0.26, -0.07, 0.10]
    odom = SimpleNamespace(w=r, poses=frame.poses(r.profile.rest))
    return old, i, odom, frame


def test_round_trip_local_feature_and_camera(tmp_path):
    old, i, odom, frame = fixture()
    measured = bridge.require_support(old, i, odom)
    np.testing.assert_allclose(measured.origin, frame.origin, atol=1e-12)
    assert abs(measured.yaw - frame.yaw) < 1e-12
    f = {
        "angle": -0.81,
        "center": [0.6, 0.1, 0.4],
        "goal": [0.35, 0.25, 0.2],
        "width": 0.04,
        "box": [10.0, 20.0, 30.0, 45.0],
    }
    found = measured.inverse().feature(measured.feature([f]))[0]
    for k, expected in f.items():
        np.testing.assert_allclose(found[k], expected)
    camera = np.array([0.08, 0.1, 1.1])
    axes = Rotation.from_euler("y", 2.0).as_matrix()
    odom.camera = lambda _: (frame.world(camera), frame.R.as_matrix() @ axes)
    lens = SimpleNamespace(K=np.array([[510.0, 0, 336], [0, 510.0, 188], [0, 0, 1.0]]))
    planner = SimpleNamespace(out=tmp_path, instruction="move object", replay=None)
    scan = bridge.LocalScan(planner, 24, (0, 8, 26), frame)
    rgb = np.zeros((16, 24, 3), np.uint8)
    with pytest.raises(ValueError):
        scan.capture(32, odom, lens, rgb)
    for k in [24, 32, 50]:
        scan.capture(k, odom, lens, rgb)
    meta = read(scan.dest / "observation.json")
    check_observation(meta)
    assert len(meta["frames"]) == 3
    for row in meta["frames"]:
        a = np.array(row["axes"])
        o = np.array(row["origin"])
        np.testing.assert_allclose(o, camera, atol=1e-12)
        np.testing.assert_allclose(a, axes, atol=1e-12)
        pixel = project(np.array(f["center"]), lens.K, o, a)
        np.testing.assert_allclose(pixel, project(frame.world(f["center"]), lens.K, *odom.camera(None)))


def test_commit_and_servo_shift_only_once():
    old, i, odom, frame = fixture()
    raw = deepcopy(scan_cmd()[0])
    f = {"center": [0.56, 0.05, 0.47], "angle": 0.2, "goal": None}
    ctrl = SimpleNamespace(looks={0, 6}, changes=[], f=f, target=np.asarray(f["center"]))
    fresh = Runner(raw, ctrl)
    saved = deepcopy(fresh)
    tr = bridge.compile_local(old, i, odom, fresh, {"features": f}, 1000, "entered")
    end = i + tr.info["bridge_ticks"]
    nxt = tr.runner
    assert nxt.policy.looks is nxt.looks
    assert nxt.looks == {k + end for k in saved.looks}
    assert fresh.looks == saved.looks
    assert nxt.last == i
    assert at(nxt.cmd, "look_left") == at(raw, "look_left") + end
    assert tr.info["ticks"] == len(nxt.cmd.ref) - i - 1
    for key in ("ref", "fingers", "hold"):
        before = getattr(old, key)
        assert getattr(nxt.cmd, key)[: i + 1].tobytes() == before.tobytes()
        np.testing.assert_array_equal(getattr(fresh.cmd, key), getattr(saved.cmd, key))
    np.testing.assert_allclose(nxt.policy.target, frame.world(f["center"]))
    assert tr.record["features"] == nxt.policy.f
    assert ctrl.f == f
    assert (nxt.cmd.ref[i:, 4:] == old.ref[i, 4:]).all()
    speed = np.linalg.norm(np.diff(nxt.cmd.ref[i : end + 1, 2, :3], axis=0), axis=1)
    assert speed.max() / DT <= 0.630001
    assert not np.shares_memory(nxt.cmd.ref, old.ref)
    check_observation(tr.info)


def test_no_splice_in_swing_or_incompatible_frame_or_grip():
    old, i, odom, frame = fixture()
    new = Runner(scan_cmd()[0])

    def compile(**kw):
        return bridge.compile_local(old, i, odom, new, {}, 1500, "x", **kw)

    with pytest.raises(ValueError, match="carrying"):
        compile(loaded=True)
    with pytest.raises(ValueError, match="stance"):
        compile(scan_frame=bridge.Frame(frame.origin + [0, 0.12, 0], frame.yaw))
    new.anchors = {0: True}
    with pytest.raises(ValueError, match="demonstration"):
        compile()
    new.anchors = {}
    old.ref[i, 5, 2] = 0.12
    with pytest.raises(ValueError, match="swing"):
        compile()
    old.ref[i, 5, 2] = old.ref[i - 1, 5, 2]
    odom.poses[4, 2] = 0.13
    with pytest.raises(ValueError, match="support"):
        compile()
    odom.poses[4, 2] = np.nan
    with pytest.raises(ValueError):
        compile()


def test_timestamp_and_splice_checks():
    old, i, _, _ = fixture()
    hold = dwell(old, i, 18)
    result = bridge.attach(old, i, hold, i + 19, "hold")
    assert len(result.ref) == i + 19
    with pytest.raises(ValueError, match="available"):
        bridge.attach(old, i, hold, i + 18, "hold")
    for field in ("fingers", "ref", "hold"):
        tail = deepcopy(hold)
        getattr(tail, field).flat[0] += 0.01
        with pytest.raises(ValueError):
            bridge.attach(old, i, tail, 2000, "hold")
    hold.ref[-1, 4, 2] = np.inf
    with pytest.raises(ValueError):
        bridge.attach(old, i, hold, 2000, "hold")


def test_anchor_keeps_stance_until_foot_lifts():
    old, i, odom, frame = fixture()
    path = Path(odom.w)
    path.walk("approach", [0.19, 0.04, 4.0], rise=0.05, period=0.61, tau=0.27, lead="left", swing=0.04)
    cmd = path.finish()
    tr = bridge.compile_local(old, i, odom, Runner(cmd), {}, 1100, "leg")
    j0 = i + tr.info["bridge_ticks"]
    for j in (4, 5):
        foot = tr.runner.cmd.ref[j0:, j]
        lift = np.flatnonzero(cmd.ref[:, j, 2] > cmd.ref[0, j, 2] + 1.0e-5)[0]
        assert (foot[: lift + 1] == old.ref[i, j]).all()
        np.testing.assert_allclose(foot[-1, :3], frame.world(cmd.ref[-1, j, :3]))
    invalid = deepcopy(scan_cmd()[0])
    invalid.ref[-1, 4, 0] += 0.13
    with pytest.raises(ValueError, match="sliding"):
        bridge.compile_local(old, i, odom, Runner(invalid), {}, 1100, "leg")


def test_uncertain_closed_hand_cannot_be_released():
    old, i, _, _ = fixture()
    s = AdaptiveSupervisor.__new__(AdaptiveSupervisor)
    s.base = Runner(old)
    s.readings = [deque([0.0] * 14), deque([0.004] * 14)]
    assert not s.unsafe_to_release(i)
    old.fingers[i, 8:] = 0.92
    assert s.unsafe_to_release(i)
    s.readings[1] = deque([0.009] * 14)
    assert s.unsafe_to_release(i)
    s.readings[1] = deque([0.0001] * 14)
    assert not s.unsafe_to_release(i)


def test_target_requires_a_unique_match_and_no_fixed_hue():
    lens = SimpleNamespace(K=np.array([[140.0, 0, 120], [0, 140.0, 75], [0, 0, 1.0]]))
    odom = SimpleNamespace(camera=lambda _: (np.array([0.0, 0.0, 1.0]), np.diag([1.0, -1.0, -1.0])))
    f = {"center": [0.0, 0.0, 0.5], "width": 0.065}
    for colour in ([230, 25, 5], [25, 58, 225], [4, 225, 60]):
        rgb = np.full((150, 240, 3), 205, np.uint8)
        assert contact.signature(rgb, [109, 65, 131, 85]) is None
        rgb[66:84, 111:129] = colour
        sig = contact.signature(rgb, [109, 65, 131, 85])
        np.testing.assert_allclose(contact.localize(sig, rgb, lens, odom, f), f["center"], atol=0.002)
        rgb[66:84, 135:153] = colour
        assert contact.localize(sig, rgb, lens, odom, f) is None
