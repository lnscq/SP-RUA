"""The supplemental ablation must not silently skip comparisons or change the input to a policy."""

import json
from copy import deepcopy

import pytest

from s2b.agent import save
from s2b.model import ROOT
from scripts.subgoal_report import MODES, check_observation, compare, manifests, pair


def test_sensor_filter_checks_nested_values():
    check_observation({"instruction": "put the cup in the sink", "evidence": {"width_mm": 57}})
    for name in ("criteria", "depth", "status", "score", "qpos", "offset_m"):
        with pytest.raises(ValueError, match="forbidden"):
            check_observation({"history": [{"extra": {name: 0}}]})


def test_equal_aggregate_does_not_hide_lost_cases():
    def sample(name, success, score):
        return {
            "case": name,
            "success": success,
            "score": score,
            "initial_decision": "match",
            "opening_responses": name,
            "all_actions": str(success),
        }

    rows = [
        {"agent": sample("a", True, 1), "geometry": sample("a", False, 0.5)},
        {"agent": sample("b", False, 0), "geometry": sample("b", True, 1)},
        {"agent": sample("c", False, 0.5), "geometry": sample("c", False, 0)},
    ]
    out = pair(rows, "agent", "geometry")
    assert out["success"] == {"wins": ["a"], "losses": ["b"], "ties": ["c"]}
    assert out["progress"] == {"wins": ["a", "c"], "losses": ["b"], "ties": []}
    assert out["equal_actions"] == 1


def test_scan_mismatch_disqualifies_comparison():
    values = {
        "task": "task",
        "case": "set/a",
        "suite": "set",
        "group": "long",
        "total": 2,
        "initial": "same",
        "scan_actions": "a",
    }
    case = {m: dict(values) for m in MODES}
    case["geometry"]["scan_actions"] = "b"
    with pytest.raises(ValueError, match="unpaired scan_actions"):
        compare([case])


def test_manifest_cannot_mix_schedules_or_versions(tmp_path):
    rows = [{"case": str(i)} for i in range(48)]
    for m in MODES:
        save(tmp_path / f"{m}.json", {"mode": m, "jobs": rows, "sources": {"controller": "version"}})
    assert manifests(tmp_path)[0] == rows
    file = tmp_path / "agent.json"
    good = json.loads(file.read_text())
    for field in ("sources", "jobs"):
        bad = deepcopy(good)
        if field == "jobs":
            bad["jobs"][-1] = bad["jobs"][0]
        else:
            bad["sources"]["controller"] = "different"
        save(file, bad)
        with pytest.raises(ValueError):
            manifests(tmp_path)


@pytest.mark.skipif(
    not (ROOT / "data/rua_v2/upstream/loop.py").is_file(), reason="requires publisher snapshot"
)
def test_cached_opening_rejects_changed_image_prompt_and_later_node(tmp_path):
    from s2b.locoman.freeze import checksum
    from scripts.subgoal_shared import cached

    source = tmp_path / "saved"
    destination = tmp_path / "computed"
    folder = destination / "baseline"
    folder.mkdir(parents=True)
    old = source / "baseline"
    req = {
        "model": "local-vlm",
        "seed": 23,
        "max_tokens": 1500,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "system": "plan",
        "observation": {"instruction": "take"},
        "image": "image.png",
    }
    save(old / "request.json", req)
    save(old / "response.json", {"choices": [{"message": {"content": "{}"}}]})
    (old / "raw.txt").write_text("{}")
    (old / "image.png").write_bytes(b"original")
    hashes = {"plan/baseline/" + f.name: checksum(f) for f in old.iterdir()}
    ask, used = cached(source, destination, hashes)
    img = folder / "image.png"
    img.write_bytes(b"altered")
    with pytest.raises(RuntimeError, match="request differs"):
        ask("plan", req["observation"], img, folder)
    img.write_bytes(b"original")
    with pytest.raises(RuntimeError, match="request differs"):
        ask("other", req["observation"], img, folder)
    with pytest.raises(RuntimeError, match="unexpected request"):
        ask("plan", req["observation"], img, destination / "agent")
    assert not used
    assert ask("plan", req["observation"], img, folder) == {}
    with pytest.raises(RuntimeError, match="unexpected request"):
        ask("plan", req["observation"], img, folder)
