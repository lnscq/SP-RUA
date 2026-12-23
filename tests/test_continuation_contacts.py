"""Synthetic sensor and command invariants for the continuation controller."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from continuation import (
    bridge,
    contact,
    custody,
    delivery,
    flank,
    grip,
    pair,
    panels,
    pedal,
    receiver,
)
from continuation.supervisor import repeated
from s2b.experience import carry, enclose, recover
from s2b.experience.coupling import at
from s2b.experience.hardware import frame
from s2b.experience.policy import Runner
from s2b.locoman.motion import Path
from s2b.onboard.body import robot
from s2b.rua.episode import scan_cmd
from scripts.subgoal_report import check_observation


@pytest.mark.parametrize("a", [-1.37, -0.57, 0.0, 0.82, 1.51])
def test_oblique_door_with_glare_and_outliers(a):
    u, v = frame(a)
    rng = np.random.default_rng(32)
    pts = (0.83 + rng.normal(scale=0.004, size=(5000, 1))) * u + rng.uniform(-0.46, 0.46, (5000, 1)) * v
    pts[:, 2] = rng.uniform(0.24, 1.5, len(pts))
    noise = rng.uniform(-0.73, 1.2, (780, 3))
    c, yaw, fraction, width = panels.plane(np.vstack([pts, noise]))
    assert abs(yaw - a) < 0.012 and abs(c @ u - 0.83) < 0.007
    assert 0.8 < fraction <= 1 and width > 0.68
    for bad in (pts[:200], pts[np.abs(pts @ v) < 0.13], pts[abs(pts @ v) > 0.30]):
        with pytest.raises(ValueError):
            panels.plane(bad)


def test_gait_absorbs_correction_only_during_swing():
    p = Path(robot())
    p.walk("step", [0.48, -0.09, 13], steps=5)
    ref = p.finish().ref.copy()
    old = ref.copy()
    bridge.align_gait(ref, np.array([0.057, -0.035, 0.0]))
    np.testing.assert_array_equal(ref[:, :, 2:], old[:, :, 2:])
    np.testing.assert_allclose(ref[-1], old[-1], atol=1e-12)
    for foot in (4, 5):
        grounded = ref[:, foot, 2] <= ref[0, foot, 2] + 0.0001
        support = grounded[1:] & grounded[:-1]
        drift = np.diff((ref - old)[:, foot, :2], axis=0)
        assert np.max(np.abs(drift[support])) < 1.0e-12
    with pytest.raises(ValueError, match="drift"):
        bridge.align_gait(old, np.array([0.54, 0.0, 0.0]))


def test_repeated_action_gate_and_sweep_evidence():
    f = {"center": [0.5, 0.1, 0.6], "goal": None, "angle": 0.0, "width": 0.064}
    r = {"features": f, "program": "sweep"}
    past = [("push", deepcopy(r))]
    assert repeated("push", r, past)
    assert not repeated("pull", r, past)
    assert not repeated("push", dict(r, technique="high"), past)
    assert not repeated("push", dict(r, features=dict(f, center=[0.6, 0.1, 0.6])), past)
    cmd = SimpleNamespace(phases={"cross_above": [0.2, 0.32]})
    pos = np.array([0.50, 0.125, 0.60])
    orig = deepcopy(f)
    for data in [[pos], [pos, None], [pos, pos + [0, 0.08, 0]]]:
        assert contact.sweep_target(cmd, 16, data, f) is None and f == orig
    assert contact.sweep_target(cmd, 16, [pos, pos + [0, 0.006, 0]], f)
    np.testing.assert_allclose(f["center"], [0.50, 0.128, 0.60])


def test_joint_obstruction_needs_a_stable_unopposed_digit():
    jam = np.zeros((14, 6))
    jam[:, 5] = 0.93
    assert custody.obstruction(jam) == "little"
    for other in (
        jam[:4],
        jam * 0,
        np.full_like(jam, np.nan),
        jam + np.array([0.18, 0, 0, 0, 0, 0]),
        jam + np.array([0, 0, 0.2, 0, 0, 0]),
    ):
        assert custody.obstruction(other) is None
    m = {"center": [0.6, -0.19, 0.7], "score": 0.72}
    f = {"center": [0.6, -0.20, 0.7], "width": 0.085, "height": 0.11}
    assert custody.still_at_source(f, m, m)
    assert not custody.still_at_source(f, None, m)
    assert not custody.still_at_source(f, m, dict(m, score=0.49))
    for shift in ([0.04, 0, 0], [0, 0, 0.05]):
        moved = dict(m, center=np.add(m["center"], shift).tolist())
        assert not custody.still_at_source(f, m, moved)


def test_loaded_turn_and_retry_preserve_every_committed_command():
    f = {
        "center": [0.69, -0.14, 0.89],
        "support": 0.765,
        "width": 0.063,
        "height": 0.25,
        "angle": -0.12,
        "goal": [0.35, -0.62, 0.51],
        "role": "drop",
        "reach_class": "hand",
        "goal_box": [435, 245, 672, 374],
    }
    k = {"portable": True, "arc": 48.0, "settle": 0.51}
    cmd = carry.make(f, k)
    p = recover.Recovery(cmd, f, k, {})
    assert receiver.needs_view(p, (376, 672, 3))
    i = at(cmd, "extract")
    odom = SimpleNamespace(w=robot(), poses=cmd.ref[i].copy())
    with pytest.raises(ValueError, match="load"):
        receiver.turn(cmd, i, odom, p, 2000)
    p.samples.extend([0.12] * 14)
    moved, ids, _, meta = receiver.turn(cmd, i, odom, p, 2000)
    assert len(set(ids)) == 3 and ids[-1] < len(moved.ref) - i
    check_observation(meta)
    for key in ("ref", "fingers", "hold"):
        np.testing.assert_array_equal(getattr(moved, key)[: i + 1], getattr(cmd, key)[: i + 1])
    assert np.all(moved.fingers[i:] == cmd.fingers[i])
    with pytest.raises(ValueError, match="time"):
        receiver.turn(cmd, i, odom, p, i + 50)
    j = at(cmd, "lift")
    base = Runner(cmd, p)
    assert custody.retry(base, j, len(cmd.ref)) is None
    attempt = custody.retry(base, j, len(cmd.ref) + 500)
    assert attempt and attempt.policy.retry and not p.retry
    assert attempt.policy.samples == p.samples and attempt.policy.samples is not p.samples
    for key in ("ref", "fingers", "hold"):
        np.testing.assert_array_equal(getattr(cmd, key)[: j + 1], getattr(attempt.cmd, key)[: j + 1])


def test_two_palm_relative_geometry_and_prefix():
    cmd = deepcopy(scan_cmd()[0])
    cmd.phases = {
        "inspect": [0, 0.12],
        "grasp": [0.12, 0.2],
        "steady": [0.20, 0.36],
        "raise_clear": [0.36, 1.24],
        "transport": [1.24, 3.16],
        "over": [3.16, 3.42],
        "position": [3.42, 3.64],
    }
    f = {
        "center": [0.45, 0, 0.45],
        "goal": [1.1, 0, 0.69],
        "support": 0.0,
        "role": "place",
        "height": 0.45,
        "width": 0.36,
        "depth": 0.36,
    }
    p = enclose.Enclose(cmd, f, {"style": "clamp"})
    cmd.ref[:, 2:4, 3:] = [1, 0, 0, 0]
    cmd.ref[:, 2:4, 1] = [0.20, -0.20]
    cmd.ref[:, 2:4, 2] = np.interp(np.arange(len(cmd.ref)), [18, 62, 160, 182], [0.23, 1.07, 1.07, 0.93])[
        :, None
    ]
    i = at(cmd, "steady")
    orig = deepcopy(cmd)
    od = SimpleNamespace(poses=cmd.ref[i].copy())
    before = pair.pair_contact(cmd, at(cmd, "grasp"), p, od)
    assert pair.approach_plane(cmd, i, p, od, before) is None
    p.locked = True
    out = pair.approach_plane(cmd, i, p, od, before)
    assert out and out["reduction_m"] > 0
    np.testing.assert_array_equal(cmd.ref[: i + 1], orig.ref[: i + 1])
    np.testing.assert_array_equal(cmd.ref[:, 4:], orig.ref[:, 4:])
    np.testing.assert_array_equal(cmd.fingers, orig.fingers)
    np.testing.assert_allclose(cmd.ref[:, 3] - cmd.ref[:, 2], orig.ref[:, 3] - orig.ref[:, 2], atol=1e-14)


def test_reject_flat_floor_and_detect_projecting_geometry():
    x = np.arange(-0.10, 0.162, 0.002)
    y = np.arange(-0.18, 0.182, 0.002)
    tile = np.full((len(x), len(y), 3), 214, np.uint8)
    tile[x <= 0] = 20
    with pytest.raises(ValueError):
        pedal.extension(tile, x, y)
    tile[(x[:, None] > 0) & (x[:, None] < 0.068) & (abs(y[None, :] - 0.011) < 0.051)] = [73, 77, 56]
    depth, offset, width, _ = pedal.extension(tile, x, y)
    assert 0.045 < depth < 0.09 and abs(offset - 0.011) < 0.027 and abs(width - 0.102) < 0.048


def test_safe_evidence_and_hold_on_invalid_reply(tmp_path, monkeypatch):
    from s2b.subgoal import agent
    from s2b.subgoal.agent import Planner

    info = {
        "floor_projection": {"views": 3, "width": 0.104, "depth": 0.057, "center": [0.3, 0.1, 0]},
        "hand": {"right": {"closed": True, "resistance": "loaded"}},
        "motion": {"steps": 4, "foot": "right_foot"},
    }
    safe = pedal.evidence(info)
    check_observation(safe)
    assert safe["matched_views"] == 3 and safe["pad_width_mm"] == 104
    assert "floor_projection" not in safe

    def invalid(*args, **kwargs):
        raise ValueError("bad decision")

    monkeypatch.setattr(agent, "request", invalid)
    planner = Planner("place item in container", tmp_path, 100)
    from PIL import Image

    rgb = np.zeros((12, 16, 3), np.uint8)
    planner.previous = Image.fromarray(rgb)
    planner.history.append({"executed": "check_receiver"})
    a = planner.propose(
        10, rgb, "check the cover", {"press_and_check": "press", "hold": "wait safely"}, safe
    )
    assert a["action"] == "hold" and planner.issued["invalid"]


def test_late_step_preserves_prefix_and_avoids_slide():
    from s2b.curves import rot

    path = Path(robot())
    path.walk("approach_pad", [0.61, 0.10, 2], lead="right", steps=6, rise=0.065)
    path.wait("check", 1.0)
    cmd = path.finish()
    end = at(cmd, "approach_pad")
    # A 24 cm final stride reserves about 3 cm between the extrapolated
    # ankle and the visual target under braking. No correction is needed.
    goal = cmd.ref[end, 5, :3] + rot(cmd.ref[end, 5, 3:]).apply([0.030, 0, 0])
    plan = pedal.correction_clock(
        cmd, 0, bridge.Frame(np.zeros(3), 0), {"center": goal}, SimpleNamespace(h=1)
    )
    i, _, foot = plan
    orig = deepcopy(cmd)
    state = SimpleNamespace(poses=cmd.ref[i].copy())
    assert pedal.align(cmd, i, state, goal, foot) is None
    state.poses[4:, :2] -= [0.049, -0.011]
    effect = pedal.align(cmd, i, state, goal, foot)
    assert 0.04 < effect["predicted_gap_m"] < 0.06
    np.testing.assert_array_equal(cmd.ref[: i + 1], orig.ref[: i + 1])
    np.testing.assert_array_equal(cmd.fingers, orig.fingers)
    for foot in (4, 5):
        grounded = cmd.ref[:, foot, 2] <= cmd.ref[0, foot, 2] + 1e-5
        drift = np.diff((cmd.ref - orig.ref)[:, foot, :2], axis=0)
        np.testing.assert_allclose(drift[grounded[1:] & grounded[:-1]], 0, atol=1e-12)
        assert np.max(np.linalg.norm(drift, axis=1)) < 0.009


def test_opening_requires_two_current_views_and_clearance_on_both_axes():
    proof = {"darkened": 0.76, "median_contrast": 0.79, "spread": 59}
    assert delivery.exposed([proof, proof])
    for weak in (
        None,
        dict(proof, spread=0),
        dict(proof, darkened=0.13),
        dict(proof, median_contrast=0.19),
    ):
        assert not delivery.exposed([proof, proof, weak])
        assert not delivery.exposed([weak, proof])
    assert not delivery.exposed([proof])
    face = {"width": 0.20, "depth": 0.40}
    load = SimpleNamespace(f={"width": 0.064})
    dst = np.array([0.13, 0.2, 0.8])
    for yaw in (-1.1, 0, 1.35):
        u, v = frame(yaw)
        for shift, ok in (
            (0.09 * u, True),
            (0.09 * v, False),
            (0.18 * u, False),
            ([0, 0, 0.05], False),
            ([0, 0, -0.17], False),
        ):
            flag, offset = delivery.over_mouth(dst - shift, dst, face, yaw, load)
            assert flag is ok
            np.testing.assert_allclose(offset, shift, atol=1e-12)


@pytest.mark.parametrize("h", [0, 1])
def test_loaded_trim_and_open_only_at_a_stable_rim(h):
    path = Path(robot())
    path.wait("rest", 0.62)
    cmd = path.finish()
    cmd.fingers[:] = np.tile([0.27, 1.1, 1.1, 1.1, 1.1, 1.1], 2)
    load = SimpleNamespace(h=h)
    i = len(cmd.ref) - 1
    orig = deepcopy(cmd)
    with pytest.raises(ValueError, match="residual"):
        delivery.trim(cmd, i, load, np.array([0.3, 0, 0]), 400)
    with pytest.raises(ValueError, match="time"):
        delivery.open_hand(cmd, i, load, i + 35)
    move, delta = delivery.trim(cmd, i, load, np.array([0.07, 0.05, 0.01]), 400)
    end = len(move.ref) - 1
    assert 0 < np.linalg.norm(delta) < 0.089
    np.testing.assert_allclose(move.ref[-1, 2 + h, :3] - orig.ref[-1, 2 + h, :3], delta)
    assert np.all(move.fingers == orig.fingers[i])
    opened = delivery.open_hand(move, end, load, 400)
    for k in ("ref", "fingers", "hold"):
        np.testing.assert_array_equal(getattr(opened, k)[: end + 1], getattr(move, k))
        np.testing.assert_array_equal(getattr(opened, k)[: i + 1], getattr(orig, k))
    assert np.all(opened.ref[i:, 4:] == orig.ref[i, 4:])
    assert np.all(opened.ref[end:] == move.ref[end])
    digits = opened.fingers[-1].reshape(2, 6)
    assert np.max(digits[h, 2:]) < 0.10
    assert np.min(digits[1 - h, 2:]) > 0.95


def test_clearance_correction_checks_observations_before_moving():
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
    i = at(cmd, "inspect")
    od = SimpleNamespace(poses=cmd.ref[i].copy())
    q = cmd.fingers[i].copy()
    assert grip.tip_clearance(cmd, i, p, od, q) is None
    row = {
        "event": "localize",
        "tick": i,
        "source": "two_views",
        "inc": [0.0, 0.0, 0.0],
        "delta": [0.0, 0.0, 0.0],
    }
    p.changes.append(row)
    before = deepcopy(cmd)
    assert grip.tip_clearance(cmd, i, p, od, q + 0.08) is None
    assert grip.tip_clearance(cmd, i, p, od, q)
    np.testing.assert_array_equal(cmd.ref[: i + 1], before.ref[: i + 1])
    np.testing.assert_array_equal(cmd.ref[:, 4:], before.ref[:, 4:])
    np.testing.assert_array_equal(cmd.fingers, before.fingers)
    np.testing.assert_allclose(cmd.ref[at(cmd, "transport") :], before.ref[at(cmd, "transport") :])
    p.retry = True
    assert grip.tip_clearance(cmd, i, p, od, q) is None


def test_projected_side_extension_needs_a_resolved_silhouette():
    K = np.array([[310.0, 0, 120.0], [0, 310.0, 90.0], [0, 0, 1.0]])
    axes = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    rgb = np.zeros((180, 240, 3), np.uint8)
    rgb[60:120, 80:137] = [19, 180, 36]

    def sides(c):
        return flank.extensions(np.array(c), 0.10, 0.13, 0, K, np.zeros(3), axes, rgb)

    assert sides([-0.1, 0, 0]) is None and sides([0.8, 0.35, 0]) is None
    left, right = sides([0.8, 0, 0])
    assert left > 0.8 and right == 0.0
    rgb[:] = 0
    assert sides([0.8, 0, 0]) is None
