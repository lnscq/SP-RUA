"""The training cross must retain unsuccessful attempts and reject incomplete comparisons."""

from copy import deepcopy

import pytest

from scripts.continuation_transfer import design
from scripts.continuation_transfer_report import summarize, validate_matrix


def test_cross_restricts_samples_to_one_training_instruction():
    records = [
        {"training_episode": "9", "instruction": "test", "task": "a"},
        {"training_episode": "3", "instruction": "test", "task": "a"},
        {"training_episode": "4", "instruction": "different", "task": "a"},
    ]
    assert design(records, 9, [3, 9]) == [(3, 3), (3, 9), (9, 3), (9, 9)]
    for rows, key, ids in (
        (records, 5, [3, 9]),
        (records, 9, [9]),
        (records + records, 9, [3, 9]),
        (records, 4, [3, 4, 9]),
        ([{**records[0], "task": "b"}, *records[1:]], 9, [3, 9]),
    ):
        with pytest.raises(ValueError):
            design(rows, key, ids)


def test_transfer_requires_complete_run_and_review():
    manifest = {
        "pairs": [[3, 3], [3, 9], [9, 3], [9, 9]],
        "choices": {"3": {}, "9": {}},
        "training_only": True,
        "model_requests": 0,
    }
    status = {"completed": {key: "dummy" for key in ("3_3", "3_9", "9_3", "9_9")}, "errors": {}}
    assert validate_matrix(manifest, status, status)[1] == [3, 9]
    bad = deepcopy(status)
    del bad["completed"]["9_9"]
    for m, s, v in (
        ({**manifest, "pairs": manifest["pairs"][:3]}, status, status),
        (manifest, status, bad),
        (manifest, bad, status),
        (manifest, status, {**status, "errors": {"3_3": "corrupt"}}),
        ({**manifest, "training_only": False}, status, status),
        ({**manifest, "model_requests": 1}, status, status),
    ):
        with pytest.raises(ValueError):
            validate_matrix(m, s, v)


def test_matching_and_transferred_starts_remain_distinct():
    rows = [
        {"reset": 3, "demo": 3, "steps": 1, "success": 0},
        {"reset": 3, "demo": 9, "steps": 2, "success": 1},
        {"reset": 9, "demo": 3, "steps": 0, "success": 0},
        {"reset": 9, "demo": 9, "steps": 0, "success": 0},
    ]
    r = summarize(rows, [3, 9])
    assert r["all"] == {"trials": 4, "first": 2, "success": 1}
    assert r["source_start"] == {"trials": 2, "first": 1, "success": 0}
    assert r["other_start"] == {"trials": 2, "first": 1, "success": 1}
    assert r["by_source"][3]["success"] == 0 and r["by_start"][3]["success"] == 1
