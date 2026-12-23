"""Trace audits must count available choices and distinguish fallback actions."""

from copy import deepcopy

import pytest

from scripts.continuation_trace import check_answer, decision_rows, paired_stats


def sample():
    begin = {
        "tick": 0,
        "previous_tick": -1,
        "choices": ["begin"],
        "check": "start",
        "answer": {"action": "begin", "remaining": [{"skill": "place"}]},
        "executed": "begin",
        "invalid": None,
        "remaining": [{"skill": "place"}],
    }
    review = {
        "tick": 300,
        "previous_tick": 0,
        "choices": ["hold", "release"],
        "check": "mouth",
        "answer": {"action": "hold", "remaining": [], "verdict": "uncertain", "observation": "unknown"},
        "executed": "hold",
        "invalid": "no response",
        "remaining": [{"skill": "place"}],
    }
    requests = {"shared": ["plan/baseline", "plan/agent/00_0000"], "live": ["plan/agent/01_0300"]}
    return [begin, review], requests


def test_trace_links_to_calls_and_marks_invalid():
    events, requests = sample()
    first, last = decision_rows("000001", events, requests)
    assert (first["source"], first["option_count"]) == ("shared", 1)
    assert (last["source"], last["option_count"], last["image_time_s"]) == ("live", 2, "6.00")
    assert last["invalid"] and last["requested"] == last["model_goals"] == ""
    assert last["executed"] == "hold" and "place" in last["kept_goals"]
    for change in ({"executed": "jump"}, {"previous_tick": 1}, {"choices": ["hold", "hold"]}):
        with pytest.raises(ValueError):
            decision_rows("000001", [events[0], {**events[1], **change}], requests)
    for shared in ([], requests["shared"] + requests["live"]):
        with pytest.raises(ValueError):
            decision_rows("000001", events, {**requests, "shared": shared})


def test_aperture_labels_are_not_model_goals():
    events, requests = sample()
    event = events[1]
    event["invalid"] = None
    row = decision_rows("000001", events, requests)[1]
    context = {"state": {"check": "source still accessible"}, "schema": {"properties": {"opening": {}}}}
    raw = {"action": "hold", "opening": "unclear", "observation": "unknown"}
    check_answer(row, event, context, raw)
    assert row["model_goals"] == "" and "place" in row["kept_goals"]
    with pytest.raises(ValueError):
        check_answer(row, event, context, dict(raw, opening="exposed"))
    normal = {"state": {"tick": 300}, "schema": {"properties": {"remaining": {}}}}
    check_answer(row, event, normal, event["answer"])
    with pytest.raises(ValueError):
        check_answer(row, event, normal, dict(event["answer"], action="release"))


def test_both_wins_and_regressions_are_checked():
    base = {"task": "demo", "program": "push", "route": "relative", "multiple": 0, "live": 0}
    first = [(dict(base, reset="a", result="fail"), []), (dict(base, reset="b", result="success"), [])]
    second = deepcopy(first)
    second[0][0]["result"] = "success"
    second[1][0]["result"] = "fail"
    totals = {"n": 2, "wins": ["a"], "losses": ["b"]}
    out = paired_stats(first, second, totals)
    assert out["wins_without_new_requests"] == out["wins_without_multiple_choices"] == ["a"]
    assert out["losses"] == out["wins"] == 1
    with pytest.raises(ValueError):
        paired_stats(first, second, dict(totals, losses=[]))
