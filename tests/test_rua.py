"""The training, retrieval, timing and pass accounting contracts of the G1 port."""

from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "vendor/LocoMan/eval").is_dir() or not (ROOT / "vendor/linker_motor").is_dir():
    pytest.skip("prepare g1 locoman before running these tests", allow_module_level=True)

from s2b.locoman.scene import DATA, load_task_timeouts, profiles
from s2b.onboard.reflect import read
from s2b.rua import (
    backend,
    batch,
    client,
    demonstrations,
    labels,
    reference,
    rehearse,
    retarget,
    score,
)


def test_published_schedule_and_single_timeout_multiplier():
    entries = profiles(DATA)
    if len(entries) != 36:
        pytest.skip("prepare full RUA task catalog first")
    raw = read(DATA / "eval_timeouts.json")["sonic_1_1"]
    times = load_task_timeouts(DATA, "sonic_1_1")["seconds"]
    assert times == {key: seconds * 2 for key, seconds in raw.items()}
    assert times["Whole-Body-Coordination/task2"] == 44
    assert len(set(labels.key(task) for task in entries)) == 36
    for task in entries:
        assert labels.title(task) and labels.category(task)
    if mj.__version__ == "3.2.0":
        keys = backend.cases()
        assert len(keys) == len(set(keys)) == 720
        assert set(keys) == {(task, f"scene_{i:02d}") for task in entries for i in range(20)}
    else:
        with pytest.raises(ValueError, match="3.2.0"):
            backend.cases()


def test_no_relaunch_or_incomplete_score(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(FileExistsError):
        batch.freeze(tmp_path, None, None, None, None)
    with pytest.raises(ValueError):
        score.aggregate([])
    with pytest.raises(FileNotFoundError):
        batch.sealed(tmp_path)


def test_robot_prefix_discards_later_channels():
    names = ["time", "tick", "elapsed", "other"]
    names += [f"qpos:body.j{i}.value[qpos{i}]" for i in range(49)]
    names += ["qpos:body.right_hand_index_1_joint.value[qpos49]", "secret"]
    rows = [",".join(names)]
    for k in range(4):
        rows.append(",".join(["0", "0", str(k * 0.02), "0", *map(str, range(50)), "not-a-number"]))
    extracted = demonstrations.human(("\n".join(rows)).encode())
    assert set(extracted) == {"root", "times", "joints", "angles"}
    assert extracted["root"].shape == (4, 7) and extracted["angles"].shape == (4, 43)
    assert np.array_equal(extracted["angles"][0], np.arange(7, 50))


def test_nearest_uses_same_instruction_then_camera():
    rgb = np.zeros((36, 64, 3), np.uint8)
    opposite = rgb + 255
    d = retarget.descriptor
    bank = dict(
        skills=[dict(instruction=x, confidence=1.0) for x in ("other", "same", "same")],
        descriptors=np.stack([d(rgb), d(opposite), d(rgb)]),
    )
    assert retarget.nearest("same", rgb, bank)[0] == 2
    assert retarget.nearest("same", opposite, bank)[0] == 1
    with pytest.raises(ValueError):
        retarget.nearest("unseen", rgb, bank)


def test_feedback_changes_only_future_wrists():
    cmd = SimpleNamespace(ref=np.zeros((185, 6, 7)))
    client.adjust(cmd, 24, np.full((2, 3), 0.01))
    assert not cmd.ref[:25].any() and not cmd.ref[144:].any()
    assert np.max(cmd.ref) == pytest.approx(0.01)
    assert not cmd.ref[:, [0, 1, 4, 5]].any() and not cmd.ref[:, :, 3:].any()
    for x in [0.026, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            client.adjust(cmd, 3, np.full((2, 3), x))


def test_wrist_learning_is_bounded_and_requires_matching_reference(tmp_path):
    cmd = SimpleNamespace(ref=np.zeros((160, 6, 7)))
    ref = cmd.ref[:-1].copy()
    np.savez(tmp_path / "feedback.npz", reference=ref, poses=ref + 0.12)
    rehearse.compensate(cmd, tmp_path)
    assert not cmd.ref[0].any() and not cmd.ref[:, [0, 1, 4, 5]].any()
    assert 0 < np.max(np.linalg.norm(cmd.ref[:, 2:4, :3], axis=2)) <= 0.055001
    with pytest.raises(ValueError):
        rehearse.compensate(cmd, tmp_path)


@pytest.mark.parametrize(
    "mode,expected,n",
    [
        ("early", "success", 3),
        ("persistent", "fail", 30),
        ("last", "success", 30),
        ("fall", "fail", 25),
        ("failure", "fail", 3),
    ],
)
def test_upstream_lifecycle_on_synthetic_trace(monkeypatch, mode, expected, n):
    if not (reference.DEST / "loop.py").is_file():
        pytest.skip("prepare the upstream scheduler")
    model = mj.MjModel.from_xml_string(
        '<mujoco><option timestep="0.0005"/><worldbody><geom name="floor" type="plane" size="3 3 .1"/><body pos="0 0 .7"><freejoint/><geom type="sphere" size=".05"/></body></worldbody></mujoco>'
    )
    w = SimpleNamespace(m=model, kp=[1] * 6, scene=dict(locoman=dict(seconds=0.6)))
    q = np.tile(model.qpos0, (31, 1))
    if mode == "fall":
        q[1:, 2] = 0.3

    class Criterion:
        persistent_success = mode == "persistent"

        def evaluate(self, d, t):
            step = round(t / 0.02)
            return dict(
                success=step == (30 if mode == "last" else 3) and mode != "fall",
                failure=mode == "failure" and step == 3,
                reason="synthetic",
            )

    monkeypatch.setattr(reference, "checker", lambda _: Criterion())
    result = reference.terminal(w, q, np.zeros((31, model.nv)))
    assert (result["status"], result["control_steps"]) == (expected, n)
    if mode == "fall":
        assert result["reason"] == "robot_fell"
    if mode == "persistent":
        assert result["first_success_s"] == pytest.approx(0.06)


def test_pass_at_one_denominator_and_partial_progress():
    from s2b.locoman.scene import TASKS

    rows = []
    for category in labels.GROUPS:
        for k in range(1, 7):
            task = category + f"/task{k}"
            for index in range(20):
                completed = 2 if index == 0 else int(index == 1)
                rows.append(
                    dict(
                        category=category,
                        task=task,
                        scene=f"scene_{index:02d}",
                        development_overlap=int(task in TASKS.values() and index == 10),
                        route="demo",
                        program="imitate",
                        success=int(completed == 2),
                        completed=completed,
                        steps=2,
                        normalized_score=completed / 2,
                        initial_goal=0,
                        double_support=1,
                        first_success_s=1.0 if completed == 2 else None,
                        feedback_updates=0,
                        reason="success" if completed == 2 else "timeout",
                        rescore=1,
                    )
                )
    report = score.aggregate(rows)
    assert report["whole"]["pass_at_1"] == pytest.approx(0.05)
    assert report["whole"]["mean_progress"] == pytest.approx(0.075)
    assert report["whole"]["partial"] == 36
    assert report["excluding_development"]["n"] == 715
    assert report["other_tasks"]["n"] == 620
    assert report["practiced_other_scenes"]["n"] == 95
    with pytest.raises(ValueError):
        score.aggregate(rows[1:] + [rows[1]])


def test_sealed_results_if_available():
    base = ROOT / "results/rua/pass1"
    if not (base / "summary.json").is_file():
        pytest.skip("no scored round")
    digests = batch.sealed(base)
    schedule = read(base / "schedule.json")
    results = read(base / "summary.json")
    assert len(schedule) == len(digests) == results["whole"]["rescored"] == 720
    assert len(set(r["xml_sha256"] for r in schedule)) == 720
    if (base / "audit.json").is_file():
        audit = read(base / "audit.json")
        assert audit["exact"] and audit["episodes"] == 720
        assert audit["ticks"] == sum(round(r["seconds"] / 0.02) for r in schedule)
    for r in schedule[::37]:
        assert batch.verify_case(base, r) == digests[str(r["id"])]
        folder = batch.folder(base, r)
        item = read(folder / "result.json")
        assert score.validate_progress(item["criteria"]) == item["completed"]
        assert item["control_steps"] <= round(r["seconds"] / 0.02)
        assert read(folder / "rescore.json")["matched"]
