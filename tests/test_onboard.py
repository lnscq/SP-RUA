"""Bounded contact primitives and the sensor-only boundary."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "vendor/LocoMan/eval").is_dir() or not (ROOT / "vendor/linker_motor").is_dir():
    pytest.skip("prepare g1 locoman before running these tests", allow_module_level=True)

from s2b.onboard import intent, memory, repertoire, skills, vision
from s2b.onboard.body import Odometry, Sample, robot, sweep


def bank():
    return json.loads((ROOT / "examples/onboard/frozen.json").read_text())


def feature(action="pull"):
    return dict(
        action=action,
        tool="right",
        center=[0.42, -0.12, 0.92],
        goal=None,
        angle=0.0,
        width=0.15,
        height=0.05,
        support=0.74,
        box=[200, 300, 350, 350],
        feature_points=25,
    )


def test_relative_bank_rejects_poses_and_ids():
    valid = memory.validate(bank())
    assert valid["format"] == "relative-skills-v1"
    for name, value in [("task", "cup"), ("root_xy", [0, 0]), ("scene", "scene_10"), ("qpos", [3.4])]:
        corrupt = deepcopy(valid)
        corrupt["skills"][0][name] = value
        with pytest.raises(ValueError):
            memory.validate(corrupt)
        with pytest.raises(ValueError):
            memory.decide([{**feature(), name: value}], "open", valid)
    for value in [1.01, False, float("nan")]:
        corrupt = deepcopy(valid)
        weights = corrupt["skills"][0]["weights"]
        weights[next(iter(weights))] = value
        with pytest.raises(ValueError):
            memory.validate(corrupt)


def test_require_lift_never_relaxed_to_slide():
    seq = [feature(), feature("carry")]
    assert len(repertoire.alternatives(seq, "open it and put it in")) == 2
    for word in ["grasp", "lift", "pick up", "hold", "carry", "upright"]:
        assert repertoire.alternatives(seq, word) == [seq]
    with pytest.raises(ValueError, match="lift"):
        memory.decide([feature("sweep")], "pick up this item", bank())
    with pytest.raises(ValueError):
        memory.decide([feature(), feature()], "open twice", bank())


def test_geometry_guard_and_bounded_search():
    features = [feature()]
    weights = dict.fromkeys(skills.layout(features), 0.0)
    item = memory.record(features, weights)
    assert memory.compatible(item, features)
    assert not memory.compatible(item, [dict(feature(), width=0.8)])
    first = repertoire.proposals(features, 12, 543, [])
    assert first == repertoire.proposals(features, 12, 543, [])
    assert len({tuple(w.values()) for w in first}) == 12
    after = repertoire.proposals(
        features, 12, 123, [dict(weights=w, reward=i / 12) for i, w in enumerate(first)]
    )
    for w in first + after:
        skills.settings(features, w)
        assert max(map(abs, w.values())) <= 1


def test_region_contract_and_optics():
    program = dict(moves=[dict(tool="right", action="pull", part="drawer handle", destination=None)])
    label = "Open the top drawer."
    assert intent.queries(program, label) == {"part_1": "top drawer handle"}
    for box in [[2, 3, 1, 4], [0, 0, 1001, 55], [0, 0, float("nan"), 9]]:
        with pytest.raises(ValueError):
            intent.combine(program, {"part_1": box}, label)
    with pytest.raises(ValueError):
        intent.validate(dict(program, ground_truth=[1, 1, 1]))
    K = np.array([[250.0, 0, 320], [0, 250.0, 180], [0, 0, 1]])
    uv = np.asarray([[3.0, 51], [341.0, 81]])
    points = vision.bearing(uv, K, np.eye(3)) * 2
    np.testing.assert_allclose(vision.project(points, K, np.zeros(3), np.eye(3)), uv)
    with pytest.raises(ValueError, match="motion"):
        vision.triangulate([np.zeros((32, 32, 3))] * 3, [np.zeros(3)] * 3, [np.eye(3)] * 3, K)


def test_stationary_odometry_from_robot_channels_only():
    if not (ROOT / "checkpoints/g1_o6_grip.yaml").is_file():
        pytest.skip("local O6 checkpoint needed")
    w = robot()
    assert "locoman" not in w.scene
    odom = Odometry(w)
    q = w.initial[w.q].copy()
    sample = Sample(q, np.zeros_like(q), np.zeros(3), np.zeros((40, 3)))
    for _ in range(6):
        odom.update(sample)
    np.testing.assert_allclose(odom.pos[:2], 0, atol=1e-12)
    assert np.isfinite(odom.poses).all() and odom.poses.shape == (6, 7)
    with pytest.raises(ValueError):
        odom.update(Sample(w.initial, np.zeros_like(q), np.zeros(3), np.zeros((40, 3))))
    motion, indices = sweep()
    assert len(motion.ref) - 1 == 185 and indices[0] == 0 and indices[-1] < 185
