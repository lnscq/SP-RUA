"""Check archive/report invariants without simulating any new evaluation scene."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not all(
    (ROOT / p).is_dir() for p in ("vendor/LocoMan/eval", "vendor/linker_motor", "data/rua_v2/upstream")
):
    pytest.skip("prepare G1 and the pinned benchmark", allow_module_level=True)

from scripts.experience_rua_report import require_valid, text_rate
from scripts.experience_upstream import load
from scripts.experience_validation import offset


def test_interventions_are_distinct_and_within_prespecified_ranges():
    for i in range(60):
        assert offset(i, "base") is None
        a, b = offset(i, "objects"), offset(i, "stance")
        assert a[:3] == [0.0, 0.0, 0.0] and 0.04 <= np.linalg.norm(a[3:]) <= 0.07
        assert len(b) == 3 and 0.04 <= np.linalg.norm(b[:2]) <= 0.08 and abs(b[-1]) <= np.deg2rad(8.0)
        assert a == offset(i, "objects") and b == offset(i, "stance")
    with pytest.raises(ValueError):
        offset(0, "unknown")


def test_incomplete_error_and_smoke_batches_are_not_published():
    _, metrics, _ = load()
    ok = dict(valid_trial=True, status="success", control_steps=110)
    fail = dict(valid_trial=True, status="fail", control_steps=943)
    error = dict(valid_trial=False, status="error")
    for batch in (
        metrics.build_summary([ok], 2),
        metrics.build_summary([ok, error], 2),
        metrics.build_summary([fail, fail], 2, smoke_test=True),
    ):
        with pytest.raises(ValueError):
            require_valid(batch, 2)
    full = metrics.build_summary([ok, fail], 2)
    require_valid(full, 2)
    assert full["mean_success_steps"] == 110
    assert text_rate(full) == "1/2（50.00%）"
    none = metrics.build_summary([fail, fail], 2)
    require_valid(none, 2)
    assert text_rate(none) == "0/2（0.00%）"


def test_changed_action_renderer_does_not_change_publisher_loop():
    from eval.sync_eval_mujoco import loop

    from scripts.experience_live import G1, official, physics
    from scripts.experience_verify import Playback

    assert official.run_loop is loop.run_loop
    assert G1.fallen is Playback.fallen is physics.Physics.fallen
    assert G1.feet_on_floor is Playback.feet_on_floor is physics.Physics.feet_on_floor
