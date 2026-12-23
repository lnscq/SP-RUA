"""Tests use synthetic outcomes only. Never open a live evaluation start."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not all(
    (ROOT / p).is_dir() for p in ("vendor/LocoMan/eval", "vendor/linker_motor", "data/rua_v2/upstream")
):
    pytest.skip("prepare G1 and the pinned benchmark", allow_module_level=True)

from scripts import continuation_rua as runner
from scripts import continuation_rua_report as report
from scripts.continuation_rua_grid import GOLD, MISS, TEAL, cell, group
from scripts.continuation_rua_report import LH, compare, credit, long_task, subgoals
from scripts.continuation_rua_review import progress


def row(done, total, scene=0):
    steps = [
        {"name": f"step {j}", "step": j, "completed": j <= done, "elapsed": j * 0.2 if j <= done else None}
        for j in range(1, total + 1)
    ]
    return {
        "task": f"{LH}/task{1 if total == 2 else 2}",
        "scene": f"scene_{scene:02d}",
        "xml_sha256": "xml",
        "camera_sha256": "cam",
        "seconds": 70,
        "instruction": "test",
        "valid_trial": True,
        "completed_atomic_steps": done,
        "total_atomic_steps": total,
        "status": "success" if done == total else "fail",
        "normalized_score": done / total,
        "score": done / total,
        "sim_seconds": 1.0,
        "criteria": {
            "scoring_revision": "ordered_prompt_subtasks_v1",
            "success": done == total,
            "completed_steps": done,
            "total_steps": total,
            "completed_atomic_steps": done,
            "total_atomic_steps": total,
            "score": done,
            "max_score": total,
            "normalized_score": done / total,
            "step_results": steps,
            "atomic_steps": deepcopy(steps),
        },
    }


def test_mixed_step_denominators_remain_separate_from_binary_success():
    a, b = row(2, 2), row(1, 3)
    score = credit([a, b])
    assert (score["full"], score["partial"], score["zero"]) == (1, 1, 0)
    assert score["pooled_rate"] == 3 / 5
    assert score["mean_completion"] == pytest.approx(2 / 3)
    assert score["step_3_rate"] == 0
    assert credit([a])["step_3_rate"] is None
    assert b["status"] == "fail"


def test_stopping_distribution_is_disjoint():
    rows = [row(n, 3, i) for i, n in enumerate([0, 1, 1, 2, 3])]
    result = long_task(rows)
    assert result["distribution"] == [1, 2, 1, 1]
    assert [g["completed"] for g in result["goals"]] == [4, 2, 1]
    assert [g["stopped_here"] for g in result["goals"]] == [1, 2, 1]
    with pytest.raises(ValueError):
        long_task([*rows, rows[0]])
    with pytest.raises(ValueError):
        long_task([*rows, row(2, 2, 5)])


def test_invalid_or_mistimed_progress_is_rejected():
    for key, val in (("score", 0), ("status", "success"), ("valid_trial", False), ("sim_seconds", 0.1)):
        with pytest.raises(ValueError):
            subgoals({**row(1, 2), key: val})
    bad = row(2, 3)
    bad["criteria"]["step_results"][1]["elapsed"] = 0.2
    bad["criteria"]["atomic_steps"][1]["elapsed"] = 0.2
    with pytest.raises(ValueError):
        subgoals(bad)
    bad = row(1, 2)
    bad["criteria"]["step_results"].reverse()
    with pytest.raises(ValueError):
        subgoals(bad)


def test_same_start_comparison_never_substitutes_a_partial_win():
    prior = [row(i, 2, i) for i in range(3)]
    now = [row(i, 2, j) for j, i in enumerate([2, 0, 1])]
    result = compare(now, prior)
    assert result["gained"] == result["lost"] == 1
    assert result["delta_pp"] == 0
    with pytest.raises(ValueError):
        compare(now, prior[::-1])
    with pytest.raises(ValueError):
        compare(now, prior[:-1])


def test_progress_overlay_uses_elapsed_time():
    steps = subgoals(row(2, 2))
    assert "0/2" in progress(steps, 0)
    assert "1/2" in progress(steps, 0.2)
    assert "2/2" in progress(steps, 0.4)
    assert "1/2" in progress(subgoals(row(1, 2)), 1)


def test_post_score_timing_uses_only_later_actions(tmp_path):
    from s2b.agent import save

    outcome = {**row(1, 3), "timeout_seconds": 1.0, "control_dt": 0.02}
    save(tmp_path / "result.json", outcome)
    save(
        tmp_path / "plan/agent/timeline.json",
        [
            {"executed": "begin", "tick": 0},
            {"executed": "release", "tick": 10},
            {"executed": "rescan", "tick": 20},
        ],
    )
    scenes = [{**outcome, "result": "result.json", "video": "review.mp4"}, row(0, 2), row(2, 2)]
    (timing,) = report.partial_timing(tmp_path, scenes)
    assert timing["last_goal"] == "step 1"
    assert timing["elapsed"] == 0.2
    assert timing["remaining"] == 0.8
    assert timing["later_actions"] == ["rescan"]


def test_heatmap_distinguishes_partial_long_horizon_scores():
    scene = {"task": f"{LH}/task2", "status": "fail", "completed_steps": "1", "total_steps": "3"}
    assert cell(scene) == (GOLD, "1/3")
    assert cell({**scene, "status": "success", "completed_steps": "3"})[0] == TEAL
    assert cell({**scene, "completed_steps": "0"})[0] == MISS
    assert cell({**scene, "task": "Bimanual-Coordination/task1"})[0] == MISS
    with pytest.raises(ValueError):
        group([scene], {"tasks": []})


def test_initial_matching_checks_all_three_rgb_frames(tmp_path):
    from s2b.agent import save

    a, b = tmp_path / "a", tmp_path / "b"
    row_data = {"id": 0}
    paths = {base: runner.batch.folder(base, row_data) / "complete.json" for base in (a, b)}
    record = {
        "hashes": {
            name: "same"
            for name in (
                "input/rgb_0000.png",
                "input/rgb_0056.png",
                "input/rgb_0129.png",
                "environment.json",
                "input/calibration.json",
                "input/observation.json",
                "chunks/000000_observation.npz",
            )
        }
    }
    for path in paths.values():
        save(path, record)
    seals = {base: {"0": runner.checksum(path)} for base, path in paths.items()}
    with (
        patch.object(report, "RUN", a),
        patch.object(runner.rua, "RUN", b),
        patch.object(runner.batch, "sealed", side_effect=lambda base: seals[base]),
    ):
        assert report.initial_pairs([row_data]) == 1
        record["hashes"]["input/rgb_0129.png"] = "different"
        save(paths[a], record)
        with pytest.raises(ValueError):
            report.initial_pairs([row_data])
        seals[a]["0"] = runner.checksum(paths[a])
        assert report.initial_pairs([row_data]) == 0


def test_control_refuses_any_started_directory(tmp_path):
    (tmp_path / "episodes" / "0000").mkdir(parents=True)
    with patch.object(runner.live, "run") as run, pytest.raises(FileExistsError):
        runner.one(tmp_path, {"id": 0}, 1)
    run.assert_not_called()


def test_new_attempt_uses_exclusive_live_feedback_without_training_overrides(tmp_path):
    from s2b.agent import save

    save(tmp_path / "manifest.json", {})
    save(tmp_path / "relative.json", {})
    spec = {"locoman": {"task": "test", "scene": "scene_01", "seconds": 40}}
    row_data = {**spec["locoman"], "id": 1, "development_overlap": False}
    dst = tmp_path / "episodes/0001"
    base = runner.live.Control

    def fake_run(environment, folder, memory, bank, port):
        assert environment == spec and folder == dst and bank == tmp_path / "bank" and port == 7
        assert not folder.exists()
        runner.live.Control("args")

    with (
        patch.object(runner.backend, "setup", return_value=spec),
        patch.object(runner, "validate", side_effect=lambda x: x),
        patch.object(runner, "Adaptive") as controller,
        patch.object(runner, "model") as model,
        patch.object(runner.live, "run", side_effect=fake_run),
        patch.object(runner.rua, "verify", return_value="digest"),
    ):
        assert runner.one(tmp_path, row_data, 7) == "digest"
        model.assert_called_once_with("qwen")
        controller.assert_called_once_with("args", limit=2000, mode="feedback", variant="feedback")
    assert runner.read(dst / "condition.json") == runner.condition(tmp_path)
    assert runner.live.Control is base
