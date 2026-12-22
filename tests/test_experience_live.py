"""Adapter tests use no benchmark rollouts."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not all(
    (ROOT / p).exists()
    for p in ("vendor/LocoMan/eval", "vendor/linker_motor", "data/rua_v2/upstream/loop.py")
):
    pytest.skip("prepare robot, task modules and upstream loop", allow_module_level=True)

from scripts.experience_live import (
    Control,
    Recorder,
    encode,
    metrics,
    official,
    physics,
)
from scripts.experience_rua import control, valid_schedule


def test_uses_publisher_modules():
    from eval.sync_eval_mujoco import loop

    assert official.run_loop is loop.run_loop
    assert (ROOT / "data/rua_v2/upstream/metrics.py").resolve() == Path(metrics.__file__).resolve()
    assert physics.integer_steps(0.4, 0.02, "settle") == 20
    assert physics.integer_steps(0.5, 0.02, "fall-hold") == 25
    assert physics.integer_steps(0.02, 0.0005, "control-dt") == 40


def test_chunk_has_one_exact_native_setpoint():
    from eval.sync_eval_mujoco import policy

    native = (np.linspace(-2.7, 2.4, 29), np.r_[np.zeros(6), np.ones(6)])
    token, hands = encode(*native)
    chunk = policy.Chunk.from_action(
        dict(motion_token=token[None], left_hand_close=hands[:1], right_hand_close=hands[1:]), 1
    )
    sent, binary = chunk.at(0)
    np.testing.assert_array_equal(binary, [0, 1])
    ctrl = object.__new__(Control)
    ctrl.pending = native
    with pytest.raises(ValueError):
        ctrl.action(np.zeros_like(sent), None, None, None, None)
    value, _, _ = ctrl.action(sent, None, None, None, None)
    assert value is native and ctrl.pending is None
    with pytest.raises(ValueError):
        encode(native[0], np.full(12, np.nan))
    with pytest.raises(ValueError):
        encode(native[0], np.ones(11))


def test_repeated_ticks_and_repeated_runs_are_rejected(tmp_path):
    recorder = Recorder(tmp_path)
    recorder.append(None, None, None, None, 0, 0)
    with pytest.raises(ValueError):
        recorder.append(None, None, None, None, 0, 0)
    (tmp_path / "episodes").mkdir()
    with pytest.raises(FileExistsError):
        control(tmp_path, 1, [18700], tmp_path)
    with pytest.raises(ValueError):
        valid_schedule([])
    with pytest.raises(ValueError):
        valid_schedule([dict(id=i, task="x", scene="scene_00") for i in range(720)])
