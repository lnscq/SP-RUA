"""Numerical, physical and reproducibility tests, offline on CPU."""

import json
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

if not (Path(__file__).resolve().parents[1] / "vendor/linker_motor").is_dir():
    pytest.skip("prepare G1 assets for the simulation tests", allow_module_level=True)

from s2b.agent import validate_lift
from s2b.curves import RotationSpline, degrees, quat, rot, fit_poses, LIMITS
from s2b.g1_o6 import SDK
from s2b.harness import attempt, replay_saved
from s2b.model import ROOT, World, DT
from s2b.policy import OFFSETS, Policy, window
from s2b.plan import compile_plan, synergy

ORIG = ROOT / "results/g1_vlm_lift"
SAMPLE = json.loads((ROOT / "examples/g1_o6_lift.json").read_text())


@pytest.fixture(scope="module")
def world():
    return World(SAMPLE["scene"])


def test_floating_base_and_contact(world):
    m = world.m
    assert m.nu == 41 and m.nq == 65
    assert m.njnt == 53
    assert m.njnt == 29 + 22 + 2
    assert m.jnt_type[0] == m.jnt_type[-1] == mj.mjtJoint.mjJNT_FREE
    assert m.neq == 10 and np.all(m.eq_type == mj.mjtEq.mjEQ_JOINT)
    assert set(m.eq_obj2id).issubset(set(world.fid))
    assert not m.body_gravcomp.any()
    assert np.isclose(m.opt.timestep, 0.002)
    assert np.allclose(m.geom_friction[(m.geom_contype | m.geom_conaffinity) != 0], [1, 0.005, 0.0001])
    assert np.isclose(m.body_mass.sum(), 34.74110294 + m.body("platform").mass[0])
    assert world.fingers == tuple(s.format(S=h) for h in "lr" for s in SDK["channels"])
    assert np.allclose(world.profile.palm, [[0.1135, -0.019, 0], [0.1135, 0.019, 0]])
    for hand in world.hand_ids:
        assert np.isclose(m.body_mass[list(hand)].sum(), 0.36998, atol=1e-5)


def test_velocity_and_torque_guards(world):
    d = world.reset()
    h = world.motor_type(world, d)
    h.decide(np.tile(synergy("wrap", 1, "g1_o6"), 2))
    qprev = h.motor.shaft.copy()
    for _ in range(100):
        h.step(d)
        assert np.max(abs(h.motor.shaft - qprev)) <= world.m.opt.timestep + 1e-9
        qprev = h.motor.shaft.copy()
        forces = h.kp * (d.ctrl[h.act] - d.qpos[h.fq]) - h.kd * d.qvel[h.fv]
        assert np.all(abs(forces) <= h.guard + 1e-8)
        mj.mj_step(world.m, d)
    assert np.min(qprev) > 0


def test_deploy(world):
    if (
        not world.deploy.is_file()
        or not (ROOT / "vendor/partymimic/checkpoints/rp1_dh116s.onnx").is_file()
    ):
        pytest.skip("requires the RP1 and G1 checkpoints")
    net = Policy(world).net
    assert [i.shape for i in net.get_inputs()] == [[930], [80], [462]]
    assert [i.shape for i in net.get_outputs()] == [[29]]
    with np.load(world.deploy.with_suffix(".check.npz"), allow_pickle=False) as d:
        y = net.run(None, {i.name: d[i.name] for i in net.get_inputs()})
        np.testing.assert_allclose(y[0], d["action"], atol=1e-4)
    assert Policy(World({})).net.get_outputs()[0].shape == [28]


def test_feedback(world):
    assert np.array_equal(OFFSETS, np.arange(-1, 10))
    ref = np.tile(world.profile.rest[None], (4, 1, 1))
    before = ref.copy()
    ref[:, 0, 0] += np.arange(len(ref)) * 0.01
    before = ref.copy()
    goal = window(ref, 1, np.array([-1, 0]))
    assert np.array_equal(ref, before)
    assert np.array_equal(goal[:2], ref[:2])
    orig = ref[np.clip(OFFSETS + 1, 0, 3)]
    assert np.array_equal(goal[:, :, 1:], orig[:, :, 1:])
    assert np.allclose(goal[:, :, 0] - orig[:, :, 0], DT * OFFSETS.clip(0)[:, None] * 0.38)


def test_angular_spline_and_time_scaling(world):
    q = quat(degrees([[0, 0, 170], [0, 30, -174], [21, -4, -156], [0, 0, 173]]))
    q[1] *= -1
    t = np.array([0.0, 0.6, 1.0, 2.0])
    f = RotationSpline(t, q)
    pose, w = f(t)
    np.testing.assert_allclose((rot(pose) * rot(q).inv()).magnitude(), 0, atol=1e-11)
    np.testing.assert_allclose(w[[0, -1]], 0, atol=1e-12)
    mid = t[1:-1]
    h = 1e-6
    diff = (rot(f(mid + h)[0]) * rot(f(mid - h)[0]).inv()).as_rotvec() / (2 * h)
    np.testing.assert_allclose(diff, w[1:-1], atol=1e-8)
    poses = np.tile(world.profile.rest[None], (2, 1, 1))
    poses[1, 2, 0] += 0.4
    poses[1, 4, 0] += 0.1
    ref, _, stats = fit_poses([0, 0.05], poses)
    assert stats["clock_scale"] > 1
    assert np.all(np.linalg.norm(np.diff(ref[:, :, :3], axis=0), axis=-1) / DT <= LIMITS + 1e-9)


def test_reject_unsafe_dsl_and_bad_shapes(world):
    raw = json.loads((ROOT / "examples/g1_o6_raw.json").read_text())
    for bad in (
        {"weld": True},
        {"qpos": [0.0]},
        {"duration": 0.0},
        {"gap": float("nan")},
        {"posture": {"drop": -0.05}},
        {"hold": True},
    ):
        program = deepcopy(raw)
        program["phases"][1].update(bad)
        with pytest.raises(ValueError):
            validate_lift(program, SAMPLE["scene"], SAMPLE["goal"])
    cmd = compile_plan(world, SAMPLE)
    cmd.ref[12, 0, 3:] = 0
    with pytest.raises(ValueError):
        cmd.check(12)
    with pytest.raises(ValueError):
        World({"robot": "g1_o6", "tracker": "../other"})


@pytest.mark.parametrize("folder", ["g1_vlm_lift", "vlm_lift"])
def test_cold_replay(folder):
    if not (ROOT / "results" / folder / "accepted/rollout.npz").is_file():
        pytest.skip("requires an archived rollout")
    r = replay_saved(ROOT / "results" / folder / "accepted")
    assert r["passed"] and max(r["max_absolute_replay_deltas"].values()) < 1e-8
    assert abs(r["metrics"]["relative_load_error"]) < 0.05


def test_from_vlm_raw(world, tmp_path):
    if not world.deploy.is_file():
        pytest.skip("requires the G1 checkpoint")
    raw = json.loads((ROOT / "examples/g1_o6_raw.json").read_text())
    spec = validate_lift(raw, SAMPLE["scene"], SAMPLE["goal"])
    cmd, log, r, h = attempt(world, spec, tmp_path)
    assert r["passed"] and len(h) == 2
    assert h[0]["failed"] == ["lift_error_m"]
    if not (ORIG / "accepted/rollout.npz").exists():
        assert np.all(log["stance"])
        return
    with np.load(ORIG / "accepted/rollout.npz", allow_pickle=False) as src:
        for k in ("ref", "qpos", "ctrl", "force", "shaft", "finger_ctrl_500hz", "object"):
            np.testing.assert_allclose(log[k], src[k], rtol=0, atol=1e-8)
    assert np.all(log["stance"])
