"""Guard scene identity, declarative planning boundaries and the saved five-task traces."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "vendor/LocoMan/eval").is_dir() or not (ROOT / "vendor/linker_motor").is_dir():
    pytest.skip("prepare g1 locoman for scene tests", allow_module_level=True)

from s2b.locoman.advice import external_advice
from s2b.locoman.audit import rescore
from s2b.locoman.library import expand
from s2b.locoman.live import validate
from s2b.locoman.motion import compile_phases
from s2b.locoman.scene import TASKS, audit, load

TASK_CASES = {
    "lid": (20, 1, False),
    "kick": (20, 1, False),
    "cart": (32, 1, True),
    "drawer": (40, 2, False),
    "pick": (26, 2, True),
}


def read(path):
    return json.loads((ROOT / path).read_text())


@pytest.mark.parametrize("task", TASKS)
def test_unchanged_environment_and_program(task):
    w = load(task)
    duration, steps, persistent = TASK_CASES[task]
    scene = audit(w)
    assert (scene["seconds"], scene["steps"], scene["persistent"]) == (duration, steps, persistent)
    assert scene["source_timestep"] == 0.0005 and scene["adapted_timestep"] == 0.002
    assert w.m.nu == 41 + len(w.extra_act)
    spec = read("examples/locoman/" + task + ".json")
    poses = read("plans/locoman/" + task + ".json")
    assert poses["scope"] == scene["scene"] == "scene_10"
    phases = expand(spec, poses["actions"])
    assert [p["name"] for p in phases] == spec["actions"]
    cmd = compile_phases(w, phases)
    assert cmd.ref.shape == (len(cmd.time), 6, 7) and cmd.fingers.shape == (len(cmd.time), 12)
    assert cmd.stats["speed_ratio"] < 1.001 and cmd.time[-1] < duration
    assert np.all(cmd.hold == 0)
    np.testing.assert_allclose(np.linalg.norm(cmd.ref[:, :, 3:], axis=-1), 1.0, atol=1e-10)


@pytest.mark.parametrize("task", TASKS)
def test_regression_trace(task):
    folder = ROOT / "results/locoman/examples" / task
    if not (folder / "rollout.npz").exists():
        pytest.skip("run python -m s2b.locoman.examples first")
    w = load(task)
    r = read(folder / "result.json")
    with np.load(folder / "rollout.npz", allow_pickle=False) as log:
        assert r["formal"] and r["valid_trial"]
        assert not np.any(log["ctrl"][:, :, w.extra_act])
        assert r["physics_steps"] == 10 * r["control_steps"]
        assert r["status"] == "success" and r["normalized_score"] == 1
        assert not r["metrics"]["fall_seen"]
        if r["persistent"]:
            assert r["sim_seconds"] == r["seconds"]
        check = rescore(w, folder, log, r)
        assert check["matched"] and check["completed"] == TASK_CASES[task][1]


def test_no_implicit_action_insertion():
    library = read("plans/locoman/pick.json")["actions"]
    program = {"actions": ["open_fingers", "close_fingers"]}
    assert [x["name"] for x in expand(program, library)] == program["actions"]
    for bad in ([], ["unknown"], ["close_fingers"] * 2, [123]):
        with pytest.raises(ValueError):
            expand({"actions": bad}, library)
    with pytest.raises(ValueError):
        expand({**program, "qpos": [0]}, library)
    with pytest.raises(ValueError):
        validate({"phases": [{"op": "wait", "name": "x", "sec": 1}] * 2})
    with pytest.raises(ValueError):
        validate({"phases": [{"op": "pose", "name": "x", "sec": 1, "ctrl": [0]}]})


def test_external_contact_advice_schema(tmp_path):
    path = tmp_path / "hints.json"
    path.write_text('{"lid": "Reach behind the screen."}')
    assert external_advice(path, "lid") == "Reach behind the screen."
    with pytest.raises(ValueError):
        external_advice(path, "pick")
    for bad in ("", None, [1], "x" * 1601):
        path.write_text(json.dumps({"lid": bad}))
        with pytest.raises(ValueError):
            external_advice(path, "lid")
