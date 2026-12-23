"""Fail closed on incomplete replays and unmatched training comparisons."""

from copy import deepcopy

import pytest

from scripts.continuation_report import counts, paired_opening, validate_batch


def batch():
    return [
        {"rows": [{"id": 1, "split": "dev", "offset": [0, 0]}], "training_only": True},
        {
            "planned": 1,
            "completed": 1,
            "errors": {},
            "episodes": {"1": {"status": "fail"}},
            "counts": {"fail": 1},
        },
        {"checked": {"000001": {}}, "errors": {}},
        {
            "valid_trials": 1,
            "planned": 1,
            "infrastructure_errors": 0,
            "successes": 0,
            "batch_complete": True,
        },
    ]


def test_reject_bad_indices_and_counts():
    original = batch()
    assert validate_batch(*original)[1]["start_delta"] == [0, 0, 0]
    for n, key, value in [
        (0, "training_only", False),
        (0, "rows", original[0]["rows"] * 2),
        (1, "errors", {"1": "exception"}),
        (1, "completed", 0),
        (1, "episodes", {}),
        (1, "counts", {"success": 1}),
        (2, "checked", {}),
        (2, "errors", {"000001": "replay mismatch"}),
        (3, "successes", 1),
        (3, "batch_complete", False),
    ]:
        changed = deepcopy(original)
        changed[n][key] = value
        with pytest.raises(ValueError):
            validate_batch(*changed)


def test_opening_binds_every_calibration_and_rgb():
    names = ["environment.json", "input/calibration.json", "input/observation.json"] + [
        f"input/rgb_{i:04d}.png" for i in (0, 56, 129)
    ]
    a = dict.fromkeys(names, "digest")
    paired_opening(a, dict(a))
    for k in names:
        b = dict(a)
        b[k] = "changed"
        with pytest.raises(ValueError):
            paired_opening(a, b)
        del b[k]
        with pytest.raises(ValueError):
            paired_opening(a, b)


def test_show_losses_and_distinguish_partial_progress():
    base = dict.fromkeys(
        (
            "old_atomic",
            "new_atomic",
            "total_atomic",
            "same",
            "old_calls",
            "new_calls",
            "shared",
            "live",
            "old_invalid",
            "new_invalid",
        ),
        0,
    )
    rows = [
        dict(base, old=1, new=0, reset="a"),
        dict(base, old=0, new=1, reset="b"),
        dict(base, old=0, new=0, new_atomic=1, reset="c", new_invalid=2),
    ]
    out = counts(rows)
    assert out["wins"] == ["b"] and out["losses"] == ["a"]
    assert out["old"] == out["new"] == 1 and out["new_atomic"] == 1
    assert out["old_invalid"] == 0 and out["new_invalid"] == 2
