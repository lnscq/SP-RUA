"""Protect sensor boundaries and timing when correcting grasp and placement motions."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from continuation import effect, grip, placement, routes
from s2b.curves import rot
from s2b.experience import carry, recover
from s2b.experience.coupling import at
from s2b.experience.policy import Runner
from s2b.model import DT
from scripts import run_continuation as run
from scripts.continuation_review import correction
from scripts.subgoal_report import BLOCKED, check_observation


def grasp(goal_z=0.95, card="enclose"):
    f = {
        "center": [0.78, 0.04, 0.66],
        "goal": [0.83, -0.02, goal_z],
        "width": 0.06,
        "height": 0.12,
        "support": 0.60,
        "role": "level",
        "angle": 0.07,
    }
    k = routes.cards()[card]["params"].copy()
    k["fine"] = 0.0
    cmd = carry.make(f, k)
    p = recover.Recovery(cmd, f, k, {})
    poses = cmd.ref[at(cmd, "surround")].copy()
    wrist = poses[2 + p.h]
    wrist[:3] = p.target - rot(wrist[3:]).apply(p.offset() + [0.086, 0.014, 0.003])
    return cmd, p, SimpleNamespace(poses=poses)


def test_preclose_uses_kinematic_error_without_moving_feet_or_releasing():
    cmd, p, odom = grasp()
    old = deepcopy(cmd)
    i = at(cmd, "surround")
    row = grip.close_residual(cmd, i, p, odom, cmd.fingers[i].copy())
    check_observation(row)
    assert row["tick"] == i
    assert correction([row], i - 1) is None
    assert correction([row], i)
    assert correction([row], i + 82) is None
    assert np.linalg.norm(row["shift"]) <= 0.0830001
    assert cmd.ref[: i + 1].tobytes() == old.ref[: i + 1].tobytes()
    assert cmd.fingers.tobytes() == old.fingers.tobytes()
    assert cmd.hold.tobytes() == old.hold.tobytes()
    assert cmd.ref[:, 4:].tobytes() == old.ref[:, 4:].tobytes()
    j = at(cmd, "transport")
    np.testing.assert_array_equal(cmd.ref[j:], old.ref[j:])
    residual = cmd.ref[:, 2 + p.h, :3] - old.ref[:, 2 + p.h, :3]
    np.testing.assert_allclose(residual[at(cmd, "settle")], row["shift"])
    assert np.max(np.linalg.norm(np.diff(residual, axis=0), axis=1)) / DT <= 0.3501
    assert cmd.phases == old.phases


@pytest.mark.parametrize("block", ["blocked", "retry", "stance", "bad_estimate", "aligned", "stopped"])
def test_preclose_refuses_unsafe_adjustment(block):
    cmd, p, odom = grasp()
    i = at(cmd, "surround")
    q = cmd.fingers[i].copy()
    if block == "blocked":
        q[p.h * 6 + 3] += 0.12
    elif block == "retry":
        p.retry = True
    elif block == "stance":
        cmd.ref[i, 5, 2] = 0.12
    elif block == "bad_estimate":
        p.target[1] = np.nan
    elif block == "aligned":
        w = odom.poses[2 + p.h]
        w[:3] = p.target - rot(w[3:]).apply(p.offset())
    else:
        p.stopped = True
    before = cmd.ref.tobytes()
    assert grip.close_residual(cmd, i, p, odom, q) is None
    assert cmd.ref.tobytes() == before


def test_landing_keeps_clearance_until_carried_over_lip():
    cmd, p, odom = grasp()
    i = at(cmd, "lift")
    p.samples.extend([0.016] * 14)
    odom.poses = cmd.ref[i].copy()
    old = deepcopy(cmd)
    row = placement.raised_surface(cmd, i, p, odom)
    check_observation(row)
    assert row["edge_reserve_m"] > 0
    assert 0 < row["lower_m"] <= 0.083
    first = at(cmd, "transport")
    assert row["entry"] == first and row["reach"] == at(cmd, "insert")
    assert correction([row], i) is None and correction([row], first)
    dz = old.ref[:, 2 + p.h, 2] - cmd.ref[:, 2 + p.h, 2]
    np.testing.assert_allclose(dz[first:], np.clip(dz[first:], 0, row["lower_m"]), atol=1e-9)
    assert abs(dz[at(cmd, "insert")] - row["lower_m"] + row["edge_reserve_m"]) < 1.0e-8
    assert abs(dz[at(cmd, "position")] - row["lower_m"]) < 1.0e-8
    assert old.ref[: first + 1].tobytes() == cmd.ref[: first + 1].tobytes()
    assert old.fingers.tobytes() == cmd.fingers.tobytes()
    np.testing.assert_array_equal(cmd.ref[at(cmd, "withdraw") :], old.ref[at(cmd, "withdraw") :])
    cmd.ref[:, 2 + p.h, 2] = old.ref[:, 2 + p.h, 2]
    np.testing.assert_array_equal(cmd.ref, old.ref)


@pytest.mark.parametrize(
    "z,samples", [(0.49, [0.02] * 14), (0.95, []), (0.95, [0.0] * 14), (0.95, [0.003] * 14)]
)
def test_never_descend_during_uncertain_grasp_or_downward_transfer(z, samples):
    cmd, p, odom = grasp(z)
    i = at(cmd, "lift")
    odom.poses = cmd.ref[i].copy()
    p.samples.extend(samples)
    before = cmd.ref.tobytes()
    assert placement.raised_surface(cmd, i, p, odom) is None
    assert cmd.ref.tobytes() == before


def test_distinguish_direction_panel_and_goal():
    f = {"contact": "kick", "receiver": "the floor"}
    assert routes.directional("Kick the ball straight ahead on the floor.", f, [])
    assert not routes.directional("Kick forward into the goal.", f, [])
    assert not routes.directional("Kick the ball forward.", dict(f, receiver="goal"), [])
    assert not routes.directional("Push the object forward.", {}, [])
    b = {"action": "push", "box": [11, 22, 113, 224]}
    assert routes.panel_request("Push the panel.", {}, [b])
    assert not routes.panel_request("Push it and then open the box.", {}, [b])
    assert not routes.panel_request("Push it.", {}, [])
    assert not routes.panel_request("Push the object into the bin.", {}, [b])


def test_release_gate_and_forecast_abstain_on_ties():
    cmd, p, odom = grasp(card="uncage")
    first = routes.release_start(cmd, p.h)
    assert at(cmd, "transport") < first < at(cmd, "release")
    candidate = routes.Candidate("grasp", Runner(cmd, p), {"features": p.f}, {})
    out, pref = effect.forecast({"a": candidate, "b": candidate}, odom.poses, effect.load())
    assert pref is None and out["a"] == out["b"]
    check_observation(out)
    cmd.fingers[at(cmd, "transport") :, p.h * 6 : p.h * 6 + 6] = 0.9
    with pytest.raises(ValueError, match="release"):
        routes.release_start(cmd, p.h)


def test_forecast_ignores_extraneous_labels_and_needs_geometry_support():
    cmd, p, odom = grasp()
    shape = effect.envelope(p.f)
    assert effect.coverage(shape, np.stack([shape])) == (False, None)
    assert not effect.coverage(shape, np.stack([shape, shape + 0.2]))[0]
    assert effect.coverage(shape, np.stack([shape, shape + 0.003]))[0]
    x = effect.encode(p.f, odom.poses, cmd, p.k)
    f = {**p.f, **{key: "must be ignored" for key in BLOCKED}}
    np.testing.assert_array_equal(effect.encode(f, odom.poses, cmd, p.k), x)
    with pytest.raises(ValueError, match="forbidden"):
        check_observation({"nested": [{"object_id": "id"}]})
    assert effect.predict(x, effect.load()).shape == (7, 4)
    with pytest.raises(ValueError, match="invalid physical"):
        effect.encode(dict(f, width=float("nan")), odom.poses, cmd, p.k)


def test_schedule_rejects_out_of_split_inputs(monkeypatch):
    monkeypatch.setattr(
        run.resets,
        "index",
        lambda: {"a": {"train": list(range(6)), "dev": [6, 7, 8], "validation": [9, 10, 11]}},
    )
    assert run.schedule("dev", [6], [0], [0, 0])[0]["id"] == 6
    for args in [("validation", [6], [0]), ("dev", None, [0, 0]), ("dev", None, [4])]:
        with pytest.raises(ValueError):
            run.schedule(*args, [0, 0])
    with pytest.raises(ValueError, match="perturbation"):
        run.schedule("dev", None, [0], [0, 0], (0, 0, 0.31))
