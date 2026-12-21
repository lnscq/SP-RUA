"""Rebuild all actuator targets from an isolated robot encoder/IMU packet."""

import numpy as np

from .body import Sample, Tracker, standby, sweep
from .skills import compile_skill


def replay(folder, features, weights):
    """No environment or world trajectory is an input to this check."""
    with np.load(folder / "encoders.npz", allow_pickle=False) as s:
        if set(s.files) != {"joint", "rate", "gyro", "delta", "warmup"}:
            raise ValueError("unexpected sensor")
        joint, rate, gyro, delta = [s[x] for x in ("joint", "rate", "gyro", "delta")]
        warmup = int(s["warmup"])
    with np.load(folder / "sensed.npz", allow_pickle=False) as prior:
        recorded = prior["body_targets"]
        hands = prior["targets"][:-1]
        poses = prior["poses"]
    if len(joint) != len(recorded) + warmup + 1:
        raise ValueError("packet length")
    ctrl = Tracker()
    idle = standby(ctrl.odom.w)
    scan, _ = sweep()
    n0 = len(scan.ref) - 1
    cmd, _, _ = compile_skill(features, weights)
    body = []
    fingers = []
    local = []
    for j, q in enumerate(joint):
        sample = Sample(q, rate[j], gyro[j], delta[j - 1] if j else np.zeros((0, 3)))
        ctrl.odom.update(sample)
        i = j - warmup
        if i < 0:
            ctrl.act(idle, 0)
            continue
        local.append(ctrl.odom.poses.copy())
        if i == len(recorded):
            break
        plan, k = (scan, i) if i < n0 else (cmd, min(i - n0, len(cmd.ref) - 1))
        target, tendon = ctrl.act(plan, k)
        body.append(target)
        fingers.append(tendon)
    for key, a, b in [("body", body, recorded), ("hands", fingers, hands), ("odometry", local, poses)]:
        if not np.array_equal(a, b):
            raise ValueError(f"{key} differs in local sensor replay")
    return dict(
        body_targets=len(body) * recorded.shape[1],
        finger_targets=len(fingers) * hands.shape[1],
        ticks=len(body),
        exact=True,
    )
