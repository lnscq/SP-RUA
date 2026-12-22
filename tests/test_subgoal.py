"""No live model or benchmark episodes required. Exercise the agent's authority boundaries."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from s2b.experience.policy import Runner
from s2b.experience.sensitivity import Guided
from s2b.rua.episode import scan_cmd
from s2b.sim import Command
from s2b.subgoal import agent, chain, motion
from s2b.subgoal.supervisor import Supervisor


def cmd(n=161):
    ref = np.zeros((n, 6, 7))
    ref[:, :, 3] = 1.0
    ref[:, 4:, 2] = 0.03
    c = Command(
        ref,
        np.zeros((n, 12)),
        np.zeros(n),
        {
            "approach": [0.0, 0.4],
            "outside": [0.4, 0.8],
            "inspect": [0.8, 0.9],
            "surround": [0.9, 1.2],
            "grasp": [1.2, 1.4],
            "lift": [1.4, 1.8],
            "transport": [1.8, 2.4],
            "position": [2.4, 2.6],
            "release": [2.6, 2.8],
            "observe": [2.8, (n - 1) / 50],
        },
    )
    c.check(12)
    return c


def goal(verb="acquire", target="item"):
    return {"skill": verb, "target": target, "effect": "visible change"}


def test_closed_vocabulary_rejects_actuators_and_unknown_operations():
    choices = {"begin": "begin approach"}
    good = {"action": "begin", "remaining": [goal()]}
    assert agent.validate(good, choices, True) == good
    for bad in [
        dict(good, ctrl=[0.0] * 41),
        dict(good, action="release"),
        dict(good, remaining=[]),
        dict(good, remaining=[goal("teleport")]),
        dict(good, remaining=[goal()] * 11),
    ]:
        with pytest.raises(ValueError):
            agent.validate(bad, choices, True)


def test_fresh_images_commits_and_deadline(monkeypatch, tmp_path):
    image = np.full((24, 36, 3), 10, np.uint8)
    accepted = [
        {"action": "begin", "remaining": [goal(), goal("place")]},
        {
            "action": "look",
            "verdict": "uncertain",
            "observation": "blocked",
            "remaining": [goal(), goal("place")],
        },
    ]
    pictures = []

    def call(prompt, state, path, folder, schema):
        assert not (
            {"score", "reward", "xml", "contacts", "qpos", "depth", "reset", "object_id"} & set(state)
        )
        pictures.append(np.array(Image.open(path)))
        return accepted[len(pictures) - 1]

    monkeypatch.setattr(agent, "request", call)
    planner = agent.Planner("move object", tmp_path, 100)
    planner.propose(0, image, "plan", {"begin": "start"}, {})
    with pytest.raises(ValueError):
        planner.propose(12, image, "review", {"look": "hold"}, {})
    with pytest.raises(ValueError):
        planner.commit("grasp", {})
    planner.commit("begin", {})
    for tick in (0, -1, 100, 101):
        with pytest.raises(ValueError):
            planner.propose(tick, image, "review", {"look": "hold"}, {})
    image[:] = 30
    planner.propose(19, image, "review", {"look": "hold"}, {})
    planner.commit("look", {})
    assert pictures[-1].shape == (48, 36, 3)
    np.testing.assert_array_equal(pictures[-1][:24], 10)
    np.testing.assert_array_equal(pictures[-1][24:], 30)
    assert [row["tick"] for row in planner.history] == [0, 19]
    assert planner.history[-1]["previous_tick"] == 0


def test_unavailable_action_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(
        agent, "request", lambda *a, **kw: {"action": "write_joints", "remaining": [goal()]}
    )
    planner = agent.Planner("inspect", tmp_path, 50)
    x = planner.propose(
        2, np.zeros((12, 12, 3), np.uint8), "select", {"advance": "move", "hold": "wait"}, {}
    )
    assert x["action"] == "hold"
    assert planner.commit("hold", {})["invalid"]


def test_subtask_cannot_delete_all_future_work():
    future = [goal("place", "cup"), goal("close", "upper drawer")]
    assert agent.preserve_pending(future, [goal("open", "upper drawer")])[-2:] == future
    assert agent.preserve_pending(future, [goal("place", "the cup")])[-1] == future[-1]
    assert chain.instruction_key(" Open THE first drawer!") == chain.instruction_key("open first drawer")
    assert chain.instruction_key("open left drawer") != chain.instruction_key("open right drawer")


def test_shift_requires_independent_agreement_and_bounded_magnitude():
    f = {"width": 0.05, "center": [0.6, 0.0, 0.7]}

    def seen(y, score=0.9):
        return {"center": [0.6, y, 0.7], "score": score}

    for x, y in [
        (None, seen(0.06)),
        (seen(0.07), seen(0.07, 0.4)),
        (seen(0.02), seen(0.02)),
        (seen(0.08), seen(-0.08)),
        (seen(0.12), seen(0.12)),
        (seen(0.06), seen(0.15)),
    ]:
        assert motion.displacement(f, x, y)[1] is None
    ev, delta = motion.displacement(f, seen(0.06), seen(0.065))
    assert ev["consistent"] and ev["horizontal_shift_mm"] == 63
    np.testing.assert_allclose(delta, [0, 0.063, 0])


def test_reaim_moves_one_wrist_only_before_transport():
    c = cmd()
    f = {"width": 0.05, "center": [0.6, 0, 0.7]}
    ctrl = Guided(c, f, {})
    r = Runner(c, ctrl)
    old = deepcopy(c)
    move = np.r_[0.03, -0.05, 0.0]
    motion.reaim(r, 20, move, {"center": [0.63, -0.05, 0.7]})
    np.testing.assert_array_equal(old.ref[:21], c.ref[:21])
    np.testing.assert_array_equal(old.ref[120:], c.ref[120:])
    np.testing.assert_array_equal(old.fingers, c.fingers)
    keep = [n for n in range(6) if n != ctrl.h + 2]
    np.testing.assert_array_equal(old.ref[:, keep], c.ref[:, keep])
    np.testing.assert_allclose(c.ref[90, ctrl.h + 2, :3] - old.ref[90, ctrl.h + 2, :3], move)
    with pytest.raises(ValueError):
        motion.reaim(r, 24, np.r_[1.0, 0.0, 0.0], {})


def test_insert_does_not_jump_rewrite_history_or_change_a_foot_in_flight():
    c = cmd()
    c.ref[:, 2, 0] = np.arange(len(c.ref)) * 0.001
    old = deepcopy(c)
    bad = motion.dwell(c, 20)
    bad.ref[-1, 3, 0] = 1.0
    with pytest.raises(ValueError):
        motion.insert(c, 20, bad, "bad")
    np.testing.assert_array_equal(old.ref, c.ref)
    assert motion.insert(c, 20, motion.dwell(c, 20), "look") == 15
    np.testing.assert_array_equal(c.ref[:21], old.ref[:21])
    np.testing.assert_array_equal(c.ref[35:], old.ref[20:])
    assert c.phases["approach"] == [0, 0.4] and c.phases["outside"] == [0.7, 1.1]
    c.ref[60, 4, 2] = 0.17
    with pytest.raises(ValueError):
        motion.insert(c, 60, motion.dwell(c, 60), "bad")


def test_tracker_preview_and_time_guards():
    supervisor = object.__new__(Supervisor)
    supervisor.base = Runner(cmd())
    supervisor.horizon = 176
    supervisor.pending = {20: {"key": "approach"}, 90: {"key": "lift"}}
    assert len(supervisor.committed(17).ref) == 21
    assert len(supervisor.committed(20).ref) == 91
    assert supervisor.can_insert(15)
    assert not supervisor.can_insert(16)
    supervisor.last = 19
    with pytest.raises(ValueError, match="checkpoint"):
        supervisor.step(20, None, None, None, None)


def test_wrist_blend_is_prefix_safe_no_base_compensation():
    a = cmd()
    b = cmd()
    a.ref[-1, 2, 0] = 0.023
    a.fingers[-1] = 0.2
    before = deepcopy(a)
    old = deepcopy(b)
    chain.reconcile(a, b)
    np.testing.assert_array_equal(b.ref[0], a.ref[-1])
    np.testing.assert_array_equal(b.fingers[0], a.fingers[-1])
    np.testing.assert_allclose(b.ref[30:], old.ref[30:])
    out = chain.segment(a, b, len(a.ref) - 1, "history")
    np.testing.assert_array_equal(out.ref[: len(a.ref)], before.ref)
    b.ref[0, 0, 0] = 0.06
    with pytest.raises(ValueError):
        chain.segment(a, b, len(a.ref) - 1, "history")
    b.ref[0, 0, 0] = 0
    b.ref[0, 2, 0] += 0.09
    with pytest.raises(ValueError):
        chain.reconcile(a, b)


def test_current_scans_use_fresh_calibration(tmp_path):
    planner = SimpleNamespace(out=tmp_path, replay=None, instruction="inspect")
    scanner = chain.Scan(planner, 50, (0, 5, 10))
    lens = SimpleNamespace(K=np.eye(3))
    image = np.zeros((20, 24, 3), np.uint8)
    for i in sorted(scanner.samples):
        sensor = SimpleNamespace(camera=lambda lens, t=i: (np.array([t / 100, 0.0, 0.0]), np.eye(3)))
        scanner.capture(i, sensor, lens, image)
    assert len(scanner.frames) == 3
    assert [r["origin"][0] for r in scanner.frames] == [0.5, 0.55, 0.6]
    assert [r["t"] for r in scanner.frames] == [1.0, 1.1, 1.2]


def test_retreat_and_new_scan_remain_on_a_single_clock():
    scan, _ = scan_cmd()
    a = cmd(200)
    a.ref[:] = scan.ref[0]
    a.phases["approach"] = [0, 1]
    a.ref[0] = scan.ref[-1]
    excursion, offset, ids = chain.retreat(a, 0)
    assert len(ids) == 3 and ids[0] == 0
    assert offset + len(scan.ref) == len(excursion.ref)
    np.testing.assert_allclose(excursion.ref[-1], scan.ref[-1])
    np.testing.assert_allclose(excursion.ref[0], a.ref[-1])
    np.testing.assert_allclose(excursion.ref[offset, 4:], scan.ref[0, 4:])


def test_deterministic_ablation_does_not_invoke_agent(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("should not query Qwen")

    monkeypatch.setattr(agent, "request", fail)
    planner = agent.Geometry("test", tmp_path, 100)
    rgb = np.zeros((10, 10, 3), np.uint8)
    for k, (options, evidence, action) in enumerate(
        [
            (["begin", "local_pick"], {}, "local_pick"),
            (["grasp", "reaim"], {}, "reaim"),
            (["repull", "sweep"], {"high_hook": True}, "repull"),
            (["repull", "sweep"], {"high_hook": False}, "sweep"),
        ]
    ):
        reply = planner.propose(k, rgb, "decision", options, evidence)
        assert reply["action"] == action
        planner.commit(action, {})


def test_source_evidence_requires_separation_and_stability():
    f = {"width": 0.07, "height": 0.108, "center": [0.6, 0.0, 0.7]}
    first = {"score": 0.85, "center": [0.60, 0.003, 0.7]}
    second = {"score": 0.82, "center": [0.60, 0.004, 0.7]}
    assert motion.source_conflict(f, first, second, [0.60, 0.16, 0.8])
    assert not motion.source_conflict(f, first, second, [0.60, 0.01, 0.7])
    assert not motion.source_conflict(f, first, dict(second, score=0.40), [0.6, 0.20, 0.96])
    assert not motion.source_conflict(f, first, dict(second, center=[0.5, 0.02, 0.69]), [0.6, 0.18, 0.96])


def test_no_task_ids_or_scene_metadata_in_online_policy():
    import ast
    import re
    from pathlib import Path

    files = (Path(__file__).resolve().parents[1] / "s2b/subgoal").glob("*.py")
    for path in files:
        body = path.read_text()
        imports = [
            n.module for n in ast.walk(ast.parse(body)) if isinstance(n, ast.ImportFrom) and n.module
        ]
        assert not any(
            i in ("mujoco", "s2b.experience.resets", "s2b.rua.backend", "s2b.locoman.scene")
            for i in imports
        )
        assert not re.search(
            r"demo_\d|scene_\d|/task\d|task_id|xml_sha256|normalized_score|xfrc_applied", body
        )


def test_judge_output_cannot_supply_coordinates_or_abandon_multiple_goals():
    ans = {
        "action": "open_access",
        "directive": "Open a drawer",
        "remaining": [goal("open", "drawer")],
        "observation": "drawer closed",
        "verdict": "uncertain",
    }
    options = {"open_access": "open", "local_pick": "place", "hold": "wait"}
    agent.validate(ans, options, False)
    with pytest.raises(ValueError):
        agent.validate(dict(ans, xyz=[0.1, 0, 0]), options, False)
    with pytest.raises(ValueError):
        agent.validate(dict(ans, directive={}), options, False)
    with pytest.raises(ValueError):
        agent.validate(ans, {"hold": "wait", "local_pick": "place"}, False)


def test_rescans_do_not_modify_start_of_future_episodes(monkeypatch):
    # Reconcile changes the wrists in-place. Even an unchosen rescan
    # candidate must not leak its pose into the cached startup trajectory.
    cached, ids = deepcopy(scan_cmd())
    pristine = deepcopy(cached)
    monkeypatch.setattr(chain, "scan_cmd", lambda: (cached, ids))
    for offset in (0.014, -0.011):
        task = cmd(200)
        task.ref[:] = pristine.ref[0]
        task.ref[0, 2:4, 0] += offset
        transition, start, _ = chain.retreat(task, 0)
        np.testing.assert_allclose(transition.ref[start], task.ref[0])
        np.testing.assert_array_equal(cached.ref, pristine.ref)
        np.testing.assert_array_equal(cached.fingers, pristine.fingers)
        np.testing.assert_array_equal(cached.hold, pristine.hold)
