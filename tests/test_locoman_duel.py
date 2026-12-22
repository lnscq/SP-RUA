"""No live inference or benchmark rollouts in these tests."""

from unittest.mock import Mock

import pytest

from s2b.onboard import intent
from s2b.rua import client
from scripts import duel_policy as policy
from scripts.codex_vision import OPENING
from scripts.locoman_duel import outcome, subset


def test_balanced_unbiased_subset():
    full = [
        {"id": j * 36 + i, "task": str(i), "scene": f"scene_{j:02d}", "development_overlap": j == 10}
        for j in reversed(range(20))
        for i in range(36)
    ]
    rows = subset(full)
    assert len(rows) == 360
    assert {r["id"] for r in rows} == set(range(360))
    rows[15] = rows[14]
    with pytest.raises(ValueError):
        subset(rows)


@pytest.mark.parametrize("arm", ["qwen", "astra"])
def test_independent_requests(arm, tmp_path, monkeypatch):
    local, remote = Mock(), Mock()
    monkeypatch.setattr(policy, "qwen", local)
    monkeypatch.setattr(policy, "invoke", remote)
    expected, other = (local, remote) if arm == "qwen" else (remote, local)
    original = client.ask
    with policy.model(arm):
        client.request(
            client.PROMPT, {"instruction": "lift"}, tmp_path / "camera.png", tmp_path / "baseline"
        )
        assert expected.call_args.kwargs["schema"] == OPENING
        for ask in (client.request, intent.ask):
            ask("check", {}, tmp_path / "camera.png", tmp_path / "review", schema={"type": "object"})
        with pytest.raises(ValueError, match="forbidden"):
            client.request(client.PROMPT, {"x": [{"score": 3}]}, None, tmp_path)
    assert expected.call_count == 3 and not other.called
    assert client.ask == intent.ask == original
    assert all("blind" not in c.kwargs for c in expected.call_args_list)


def test_pair_requires_same_images():
    a = {"status": "success", "initial": {str(i): str(i) for i in range(6)}}
    b = {**a, "status": "fail"}
    assert outcome(a, b) == "qwen_only"
    assert outcome(b, a) == "astra_only"
    assert outcome(a, a) == "both_pass"
    assert outcome(b, b) == "both_fail"
    with pytest.raises(ValueError):
        outcome(a, {**b, "initial": {**a["initial"], "0": "changed"}})
