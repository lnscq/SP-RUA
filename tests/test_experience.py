"""Contracts for the frozen contact policies, independent of official results."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "vendor/LocoMan/eval").is_dir() or not (ROOT / "vendor/linker_motor").is_dir():
    pytest.skip("prepare G1 and LocoMan assets", allow_module_level=True)

from s2b.experience import paired_skill, policy, recover, resets, sequence
from s2b.experience.coupling import at
from s2b.onboard.reflect import read
from s2b.sim import Command

BANK = ROOT / "experience"


def test_policy_conditions_are_contact_types():
    skills = policy.library(BANK)
    assert skills["pinch"]["params"] == skills["covered"]["params"]
    assert skills["pinch"]["settings"] == dict(retry=False)
    assert skills["covered"]["settings"] == dict(retry=False, inhibit_release=True)
    cards = read(BANK / "lessons.json")
    assert all(set(("when", "action", "verify", "stop", "scope")) <= set(c) for c in cards)
    assert {entry for c in cards for entry in c["operations"]} == set(skills)
    for file in ("options.json", "lessons.json"):
        text = (BANK / file).read_text()
        assert not any(key in text for key in ("task_id", "scene_", "/task", "instruction", "episode_index"))


def test_grip_estimate_is_conservative():
    assert recover.signal([0.0] * 5)[0] == "unknown"
    assert recover.signal([0.0] * 14)[0] == "empty"
    assert recover.signal([0.00001, 0.02] * 7)[0] == "unknown"
    assert recover.signal([0.015] * 14)[0] == "loaded"


def test_no_repeated_tail_or_future_sensing():
    ref = np.zeros((4, 6, 7))
    ref[:, :, 3] = 1
    cmd = Command(ref, np.zeros((4, 12)), np.zeros(4))
    runner = policy.Runner(cmd)
    assert runner.needs_image(3) and not runner.needs_image(1)
    runner.step(3, None, None, None, None)
    assert not runner.needs_image(3)
    assert not np.any(runner.step(3, None, None, None, None))


def test_empty_and_blocked_keep_preceding_actions_intact():
    for op in ("pinch", "covered"):
        details = dict(
            center=[0.66, 0.0, 0.82],
            width=0.059,
            height=0.136,
            goal=[0.55, -0.26, 0.42],
            support=0.75,
            role="drop",
            angle=0.0,
        )
        d = dict(route="contact", program=op, features=details, lessons=policy.library(BANK)[op]["lessons"])
        runner = policy.compile_program(d, BANK, {})
        cmd = runner.cmd
        i = at(cmd, "lift") if op == "pinch" else at(cmd, "position")
        prefix = cmd.ref[:i].copy()
        if op == "pinch":
            # An empty close triggers a bounded retreat and no repeated approach.
            runner.policy.samples.extend([0.0] * 13)
            runner.step(i, None, cmd.fingers[i], None, None)
            assert len(cmd.ref) == i + 1 + recover.OPEN and not runner.policy.retry
        else:
            grip = cmd.fingers[at(cmd, "grasp")].copy()
            runner.step(i, None, grip, None, None)
            assert len(cmd.ref) == i + 1
            np.testing.assert_array_equal(cmd.fingers[-1], grip)
        np.testing.assert_array_equal(cmd.ref[:i], prefix)
        assert runner.policy.stopped and "release" not in cmd.phases
        cmd.check(12)


def test_multi_contact_segments_and_brief_motion():
    fingers = np.zeros((240, 12))
    fingers[2:6, 2:6] = 1
    fingers[35:95, 8:12] = 1
    fingers[115:210, 2:6] = 1
    stages = sequence.spans(fingers)
    assert [h for a, b, h in stages] == [1, 0]
    assert abs(stages[0][0] - 35) <= 2 and abs(stages[1][1] - 210) <= 2


def test_bilateral_interpolation_depends_on_height():
    profile = policy.library(BANK)["wide"]["params"]
    start = profile["transition"]

    def query(z):
        f = dict(center=[0.5, 0, z], width=0.44, angle=0.1, depth=0.21, height=0.23, role="lift")
        return paired_skill.adapt(f, profile)[1]["drop"]

    assert query(start + 0.03) == pytest.approx(profile["upright"]["drop"])
    assert query(start - 0.115) == pytest.approx(0.5 * (query(start) + query(start - 0.24)))
    assert query(start - 0.24) == pytest.approx(profile["lower"]["drop"])


def test_holdout_split():
    if not (resets.DATA2 / "split.json").exists():
        pytest.skip("no local split")
    groups = [set(resets.ids(p)) for p in ("train", "dev", "validation")]
    assert [len(g) for g in groups] == [216, 108, 108]
    assert len(set.union(*groups)) == 432


def test_bilateral_shared_displacement_is_reported_for_both_wrists():
    """A three-vector from bilateral landing is a common shift, with no active hand index."""

    class Landing:
        def __init__(self):
            self.looks = {1}
            self.changes = []

        def __call__(self, cmd, i, odom, q, rgb, lens):
            shift = [0.01, -0.02, 0.03]
            cmd.ref[i + 1 :, 2:4, :3] += shift
            self.changes.append(dict(stage="level", tick=i, delta=shift))

    ref = np.zeros((4, 6, 7))
    ref[:, :, 3] = 1
    runner = policy.Runner(Command(ref, np.zeros((4, 12)), np.zeros(4)), Landing())
    recorded = runner.step(1, None, None, None, None)
    np.testing.assert_array_equal(recorded, [[0.01, -0.02, 0.03]] * 2)
    np.testing.assert_array_equal(recorded, ref[2, 2:4, :3])
    assert not ref[:2, :, :3].any()
