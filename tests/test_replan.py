"""Sensor-only recovery tests, including weak evidence, timing and cache isolation."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from s2b.experience.policy import Runner
from s2b.replan import actions, recall, scene
from s2b.replan.measure import aperture
from s2b.replan.supervisor import RepairSupervisor, new_angle
from s2b.rua.episode import scan_cmd
from s2b.subgoal import agent, chain
from scripts.replan_eval import jobs


def proposal(**kw):
    x = {
        "need": "transfer",
        "item": "blue cup",
        "destination": "upper left drawer",
        "posture": "upright",
        "mechanism": "slide",
        "grip": "handle on the upper left drawer",
        "mechanism_role": "destination",
        "state": "open",
        "reason": "visible gap",
    }
    return scene.validate({**x, **kw})


def patch_images():
    rgb = np.zeros((150, 220, 3), np.uint8)
    rgb[50:74, 60:95] = np.random.default_rng(41).integers(0, 256, (24, 35, 3), dtype=np.uint8)
    new = np.roll(np.roll(rgb, -15, 0), 24, 1)
    return rgb, new, recall.normalize([60, 50, 95, 74], rgb.shape)


def test_visual_association_is_checked_in_new_image():
    image, new, b = patch_images()
    memory = recall.Recall()
    memory.note(40, image, "a blue cup", b)
    match = memory.search(new, "the cup", 100)
    np.testing.assert_array_equal(recall.extent(match["box"], new.shape), [84, 35, 119, 59])
    assert memory.search(new, "a red cup", 100) is None
    assert memory.search(new, "a blue cup", 40) is None
    assert memory.search(image * 0, "a blue cup", 100) is None
    new[80:104, 10:45] = image[50:74, 60:95]
    assert memory.search(new, "cup", 100) is None


def test_qualifiers_and_reprojection_guard():
    assert not recall.related("upper right handle", "upper left handle")
    assert not recall.related("a red cup", "green cup")
    assert recall.related("the upper left drawer", "handle on upper left drawer")
    assert not recall.agrees([0, 0, 10, 12], [0, 0, 999, 999])
    assert not recall.agrees([0, 0, 10, 12], [10, 0, 20, 12])
    assert recall.agrees([0, 0, 10, 12], [1, 0, 12, 10])
    for box in ([1, 0, 3, 0], [0, -1, 9, 9], [0, 0, True, 9], [0, 0, 1001, 1000], [0, 0, float("nan"), 9]):
        assert not recall.valid(box)


def test_crop_preserves_full_calibrated_frame():
    img = np.zeros((376, 672, 3), np.uint8)
    for b in ([3, 4, 52, 74], [507, 520, 650, 700], [950, 890, 1000, 999]):
        patch, window = recall.crop(img, b)
        x, y, r, t = window
        xy = recall.extent(b, img.shape) - np.tile([x, y], 2)
        region = recall.normalize(xy, [t - y, r - x])
        restored = recall.restore(region, window, img.shape)
        np.testing.assert_allclose(restored, b, atol=2)
        assert patch.size and recall.restore(None, window, img.shape) is None


def test_no_direct_actuation_or_invalid_physical_goal():
    for kw in (
        {"item": ""},
        {"state": "certain"},
        {"mechanism": "none", "need": "access"},
        {"grip": ""},
        {"ctrl": [1, 2, 3]},
        {"destination": None},
        {"need": "teleport"},
    ):
        with pytest.raises(ValueError):
            proposal(**kw)
    assert actions.disposition(proposal(mechanism_role="source")) == "destination"


def test_visual_memory_cannot_supply_unconfirmed_action(monkeypatch, tmp_path):
    image, new, b = patch_images()
    s = object.__new__(scene.Session)
    s.rgb, s.tick, s.dest = new, 110, tmp_path
    s.scan = SimpleNamespace(dest=tmp_path)
    (tmp_path / "observation.json").write_text('{"instruction":"put it away"}')
    recall_book = recall.Recall()
    recall_book.note(0, image, "blue cup", b)

    def locate(name, arr, prompt, names, spec):
        return dict.fromkeys(names, None)

    monkeypatch.setattr(s, "ask", locate)
    assert s.locate(proposal(), recall_book)["target"] == []
    assert s.locate(proposal(), recall_book, focused=True)["target"] == []


def test_motion_requires_opening_large_enough_for_the_object():
    handle = {"angle": 0.0, "center": [0.52, 0.04, 0.68], "support": 0.75, "height": 0.07, "width": 0.125}
    item = {"center": [0.75, 0.04, 0.8], "support": 0.75, "width": 0.076, "height": 0.10}
    for gap in (0.01, 0.03, 0.081):
        with pytest.raises(ValueError):
            aperture(handle, gap, item)
    assert 0.52 < aperture(handle, 0.16, item)[0] < 0.68
    assert actions.can_slide("Put the object in the cabinet", handle, item)
    assert not actions.can_slide("Lift the object into the cabinet", handle, item)
    assert not actions.can_slide("Put it in", handle, dict(item, center=[0.75, 0.25, 0.8]))


def test_both_physical_view_changes_have_fresh_samples_and_preserve_prefix():
    scan = scan_cmd()[0]
    original = deepcopy(scan)
    for pitch in (-12, 14):
        new, ids = new_angle(pitch)
        assert len(set(ids)) == 3 and 0 < min(ids) < max(ids) < len(new.ref) - 1
        assert np.linalg.norm(new.ref[ids[0], 1] - scan.ref[-1, 1]) > 0.04
        np.testing.assert_allclose(
            new.ref[:, 4:, :], np.repeat(new.ref[:1, 4:, :], len(new.ref), axis=0), atol=1e-6
        )
        chain.reconcile(scan, new)
        seq = chain.segment(scan, new, len(scan.ref) - 1, "test")
        np.testing.assert_array_equal(seq.ref[: len(scan.ref)], original.ref)
        np.testing.assert_array_equal(scan.ref, original.ref)
    with pytest.raises(ValueError):
        new_angle(80)


def test_dispatch_never_offers_an_overtime_or_discontinuous_trajectory():
    cmd = deepcopy(scan_cmd()[0])
    runner = Runner(cmd)
    frame = SimpleNamespace(bank=None, memory=None, base=runner, horizon=len(cmd.ref), leg=0)
    menu = actions.Menu(frame, len(cmd.ref) - 1, None)
    prefix = cmd.ref.copy()
    with pytest.raises(ValueError, match="available"):
        menu.offer("grasp", "go", Runner(deepcopy(cmd)), {"program": "pinch"}, "image")
    assert not menu.ready
    frame.horizon = 3 * len(cmd.ref)
    bad = deepcopy(cmd)
    bad.ref[0, 4, 0] += 0.05
    with pytest.raises(ValueError):
        menu.offer("grasp", "go", Runner(bad), {"program": "pinch"}, "image")
    assert not menu.ready
    menu.offer("grasp", "go", Runner(deepcopy(cmd)), {"program": "pinch"}, "image")
    np.testing.assert_array_equal(menu.ready["grasp"][1].cmd.ref[: len(prefix)], prefix)
    np.testing.assert_array_equal(cmd.ref, prefix)


def test_failed_compile_is_returned_to_agent_before_retry(tmp_path, monkeypatch):
    ctrl = object.__new__(RepairSupervisor)
    ctrl.bank = ctrl.memory = None
    ctrl.feedback, ctrl.explored, ctrl.regions = [], set(), {}
    ctrl.last_proposal = None
    ctrl.recall = recall.Recall()
    ctrl.log, ctrl.early, ctrl.pending = [], {}, {}
    ctrl.halted = False
    ctrl.base = Runner(deepcopy(scan_cmd()[0]))
    ctrl.nscan, ctrl.horizon = 185, 3000
    ctrl.record = {"program": "draw"}
    ctrl.planner = agent.Planner("put it away", tmp_path / "agent", 3185)
    rgb = np.zeros((20, 26, 3), np.uint8)
    goal = {"skill": "place", "target": "cup", "effect": "cup put away"}
    close = {"skill": "close", "target": "drawer", "effect": "closed"}
    asked = []

    def choose(prompt, state, img, dest, schema):
        asked.append(deepcopy(state))
        if len(asked) == 1:
            return {"remaining": [goal, close], "action": "begin"}
        return {
            "remaining": [goal],
            "verdict": "uncertain",
            "observation": "occluded",
            "action": "focus" if len(asked) == 2 else "hold",
        }

    monkeypatch.setattr(agent, "request", choose)
    ctrl.planner.propose(0, rgb, "opening", {"begin": "go"}, {})
    ctrl.planner.commit("begin", {})
    ctrl.rescan = chain.Scan(ctrl.planner, 100, (0, 3, 6))
    ctrl.rescan.frames = [{"t": 2.0, "image": "rgb_0100.png"}]
    Image.fromarray(rgb).save(ctrl.rescan.dest / "rgb_0100.png")
    monkeypatch.setattr(scene.Session, "propose", lambda *args: proposal())
    monkeypatch.setattr(scene.Session, "locate", lambda *args, **kwargs: {})

    def refuse(*args):
        raise ValueError("no observed handle")

    monkeypatch.setattr(actions.Menu, "build", refuse)
    i = len(ctrl.cmd.ref) - 1
    ctrl.last = i
    ctrl.dispatch(i, rgb)
    assert not ctrl.halted and i + 14 in ctrl.pending
    assert asked[-1]["evidence"]["rejected"][0]["reason"] == "no observed handle"
    assert "place_object" not in asked[-1]["choices"]
    ctrl.last = i + 14
    ctrl.dispatch(i + 14, rgb)
    assert asked[-1]["evidence"]["previous_feedback"][0]["failures"][0]["reason"] == "no observed handle"
    assert "focus" not in asked[-1]["choices"]
    assert ctrl.halted and not ctrl.pending and ctrl.planner.remaining == [goal, close]


def test_observation_actions_have_finite_budget():
    ctrl = object.__new__(RepairSupervisor)
    ctrl.base = Runner(deepcopy(scan_cmd()[0]))
    i = len(ctrl.cmd.ref) - 1
    ctrl.explored = {"focus", "look_high"}
    ctrl.feedback = [{}, {}]
    ctrl.horizon = 5000
    assert list(ctrl.observation_options(i)) == ["revise"]
    ctrl.feedback.append({})
    assert not ctrl.observation_options(i)
    ctrl.feedback = []
    ctrl.horizon = i + 15
    assert not ctrl.observation_options(i)


def test_pairs_are_disjoint_training_subsets():
    from s2b.experience import resets

    if not (resets.DATA2 / "split.json").is_file():
        pytest.skip("requires the training split from python3 -m s2b.experience.resets")
    dev, val = jobs("dev"), jobs("validation")
    assert len(dev) == len(val) == 18
    assert not {r["id"] for r in dev} & {r["id"] for r in val}
    assert {r["task"] for r in dev} == {r["task"] for r in val}
    with pytest.raises(ValueError):
        jobs("test")
