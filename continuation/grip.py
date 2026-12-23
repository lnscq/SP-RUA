"""Correct an approaching open palm while keeping a loaded hand out of reach-back logic."""

import numpy as np

from s2b.curves import rot, smooth
from s2b.experience.coupling import at
from s2b.experience.recover import Recovery
from s2b.experience.sensitivity import cap, lag
from s2b.model import DT
from s2b.subgoal import motion


def close_residual(cmd, i, p, odom, q):
    if (
        not isinstance(p, Recovery)
        or p.stopped
        or i != at(cmd, "surround")
        or not motion.stable(cmd, i)
        or lag(q, cmd.fingers[i], p.h) > 0.004
    ):
        return None
    end = at(cmd, "settle")
    if end - i < 14 or np.max(cmd.fingers[i, p.h * 6 + 2 : p.h * 6 + 6]) > 0.32:
        return None
    w = odom.poses[2 + p.h]
    R = rot(w[3:])
    width = p.f["width"]
    error = R.inv().apply(p.target - w[:3]) - p.offset()
    if not np.isfinite(error).all() or np.linalg.norm(error) > 0.14:
        return None
    if error[0] < max(0.026, 0.56 * width) and error[1] * p.s > -0.54 * width:
        return None
    # The centre must be inside the finger curl, with minimal motion into the supporting plane.
    move = error.copy()
    move[1] -= p.s * min(0.014, 0.24 * width)
    move[2] = np.clip(move[2] - 0.004, -0.016, 0.018)
    move[0] = np.clip(move[0] + 0.003, -0.028, 0.082)
    move[1] = np.clip(move[1], -0.068, 0.068)
    delta = cap(R.apply(move), min(0.083, 0.35 * (end - i) * DT / 2.25))
    if p.retry:
        return None
    p.shift(cmd, i, end, delta)
    t = np.arange(i, len(cmd.ref))
    if error[0] > 0.055:
        # Share large forward changes with the torso instead of extending a fully stretched arm.
        lean = cap(np.r_[delta[:2] * 0.48, 0.0], 0.038)
        wgt = smooth((t - i) / (end - i)) * smooth(
            (at(cmd, "transport") - t) / max(1, at(cmd, "transport") - at(cmd, "lift"))
        )
        cmd.ref[i:, :2, :3] += wgt[:, None, None] * lean[None, None]
    cmd.check(12)
    return {"event": "preclose_residual", "tick": i, "shift": delta.tolist(), "local_error": error.tolist()}
