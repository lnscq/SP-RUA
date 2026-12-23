"""Correct an approaching open palm while keeping a loaded hand out of reach-back logic."""

import numpy as np
from scipy.spatial.transform import Rotation

from s2b.curves import rot, smooth
from s2b.experience.coupling import at
from s2b.experience.recover import Recovery
from s2b.experience.sensitivity import cap, lag
from s2b.model import DT
from s2b.subgoal import motion


def stage_entry(cmd, i, p, odom, q):
    """Compensate a short approach before the fingers cross the near side of a broad object."""
    if not isinstance(p, Recovery) or p.stopped or p.retry or i != at(cmd, "inspect"):
        return None
    last = p.changes[-1] if p.changes else {}
    if (
        last.get("source") != "two_views"
        or last.get("tick") != i
        or not motion.stable(cmd, i)
        or lag(q, cmd.fingers[i], p.h) > 0.004
        or np.max(cmd.fingers[i, p.h * 6 + 2 : p.h * 6 + 6]) > 0.32
    ):
        return None
    j = 2 + p.h
    wrist = odom.poses[j]
    r = rot(wrist[3:])
    delta = r.inv().apply(np.subtract(last["inc"], last["delta"]))
    width = p.f["width"]
    if not np.isfinite(delta).all() or not max(0.06, width * 0.55) < delta[0] < 0.155:
        return None
    finish, settle = at(cmd, "surround"), at(cmd, "settle")
    if finish - i < 40 or settle - finish < 18:
        return None
    addition = np.array([min(0.136, delta[0] + 0.21 * width), np.clip(delta[1] * 0.7, -0.051, 0.051), 0.0])
    shift = r.apply(addition)
    shift[2] = np.clip(0.068 - p.f["height"] / 2, 0.0, 0.022)
    p.shift(cmd, i, finish, shift)
    # Use most of the open approach for forward extension. Only then move
    # laterally so a protrusion cannot block the fingertips from the side.
    ticks = np.arange(i, finish)
    u = (ticks - i) / (finish - i)
    relative = r.inv().apply(cmd.ref[finish, j, :3] - cmd.ref[i, j, :3])
    transition = np.stack([smooth(u / 0.80), smooth((u - 0.36) / 0.64), smooth(u)], axis=-1)
    cmd.ref[i:finish, j, :3] = cmd.ref[i, j, :3] + r.apply(transition * relative)
    t = np.arange(i + 1, at(cmd, "transport"))
    rollin = smooth((t - i) / (finish - i)) * smooth(
        (at(cmd, "transport") - t) / (at(cmd, "transport") - at(cmd, "lift"))
    )
    angle = min(0.235, 1.72 * delta[0])
    for body, gain in ((0, 0.74), (1, 1.0)):
        pose = rot(cmd.ref[t, body, 3:]) * Rotation.from_euler("y", angle * gain * rollin[:, None])
        cmd.ref[t, body, 3:] = pose.as_quat(scalar_first=True)
    cmd.check(12)
    p.staged_entry = True
    return {
        "event": "stage_entry",
        "tick": i,
        "until": settle,
        "residual_m": float(delta[0]),
        "shift": shift.tolist(),
        "pitch_rad": float(angle),
    }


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
    staged = getattr(p, "staged_entry", False)
    if not staged and error[0] < max(0.026, 0.56 * width) and error[1] * p.s > -0.54 * width:
        return None
    # The centre must be inside the finger curl, with minimal motion into the supporting plane.
    move = error.copy()
    move[1] -= p.s * min(0.014, 0.24 * width)
    move[2] = np.clip(move[2] - 0.004, -0.016, 0.018)
    move[0] = np.clip(move[0] + 0.003, -0.028, 0.082)
    move[1] = np.clip(move[1], -0.068, 0.068)
    if staged:
        move[0] = np.clip(error[0] + 0.010, -0.02, 0.07)
        move[1] = np.clip(error[1] - p.s * 0.007, -0.060, 0.060)
        move[2] = np.clip(error[2] + max(0, 0.067 - p.f["height"] / 2), -0.008, 0.022)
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


def carry_clear(cmd, i, p, odom):
    """Back away from an obstructed worktop before starting a downward transfer."""
    if (
        not isinstance(p, Recovery)
        or not getattr(p, "staged_entry", False)
        or p.stopped
        or "insert" not in cmd.phases
        or i != at(cmd, "lift")
        or p.f["goal"][2] >= p.f["support"]
    ):
        return None
    from s2b.experience.recover import signal

    if signal(p.samples)[0] != "loaded":
        return None
    j = 2 + p.h
    out, low, inside, release = (at(cmd, k) for k in ("extract", "transport", "insert", "release"))
    if not i < out < low < inside < release:
        return None
    r = rot(odom.poses[j, 3:])
    d = r.inv().apply(odom.poses[4:, :3].mean(0) - cmd.ref[i, 4:, :3].mean(0))
    if np.linalg.norm(d[:2]) > 0.32:
        return None
    t = np.arange(i, at(cmd, "withdraw"))
    # Continue carrying the lateral correction in the retracted configuration.
    # Recover the forward part only on the final reach toward the lower shelf.
    a = smooth((t - i) / (low - i))
    b = smooth((t - low) / (inside - low))
    fade = smooth((at(cmd, "withdraw") - t) / (at(cmd, "withdraw") - release))
    dv = np.zeros((len(t), 3))
    dv[:, 0] = np.clip(-d[0], 0, 0.175) * b
    dv[:, 1] = np.clip(-d[1], -0.108, 0.108) * a
    dv[:, 2] = (
        min(0.06, p.f["height"] * 0.53) * smooth((t - i) / (out - i)) * smooth((low - t) / (low - out))
    )
    cmd.ref[t, j, :3] += r.apply(dv) * fade[:, None]
    cmd.check(12)
    return {"tick": i, "event": "carry_clear", "stance_error": d.tolist(), "until": inside}


def tip_clearance(cmd, i, p, odom, q):
    """Keep a tall, narrow load out of the finger sweep on the approach."""
    if (
        not isinstance(p, Recovery)
        or p.stopped
        or p.retry
        or i != at(cmd, "inspect")
        or p.f["height"] < 2.7 * p.f["width"]
        or not motion.stable(cmd, i)
        or lag(q, cmd.fingers[i], p.h) > 0.004
    ):
        return None
    row = p.changes[-1] if p.changes else {}
    if row.get("event") != "localize" or row["tick"] != i:
        return None
    wrist = odom.poses[p.h + 2]
    r = rot(wrist[3:])
    local = r.inv().apply(np.subtract(row["inc"], row["delta"]))
    if not np.isfinite(local).all() or np.linalg.norm(local) > 0.070 or abs(local[0]) > 0.026:
        return None
    # Missing lateral clearance on entry is particularly likely to topple
    # high-aspect-ratio objects. Reserve a fraction of one radius, then close.
    inward = local[1] * p.s
    w = p.f["width"]
    if -0.48 * w <= inward <= -0.14 * w:
        return None
    if inward < -0.48 * w and row.get("source") != "two_views":
        return None
    gap = np.clip(inward + 0.23 * w, -0.030, 0.030)
    shift = r.apply([0.0, p.s * gap, 0.0])
    p.shift(cmd, i, at(cmd, "surround"), shift)
    return {"tick": i, "event": "protect_upright", "shift": shift.tolist(), "remaining_m": float(inward)}


def outside_arc(cmd, i, p, odom):
    """Reserve a free approach corridor for the open thumb before the palm comes level."""
    if (
        not isinstance(p, Recovery)
        or p.stopped
        or p.retry
        or p.f["height"] < 2.7 * p.f["width"]
        or not motion.stable(cmd, i)
        or "preshape" not in cmd.phases
    ):
        return None
    ready, entry, end = (at(cmd, phase) for phase in ("preshape", "outside", "inspect"))
    finish = at(cmd, "surround")
    if not i + 28 < ready < entry <= end < finish - 18:
        return None
    wrist = 2 + p.h
    r = rot(cmd.ref[entry, wrist, 3:])
    lateral = r.apply([0.0, float(p.s), 0.0])
    lateral[2] = 0
    lateral /= np.linalg.norm(lateral)
    drift = odom.poses[4:, :3].mean(0) - cmd.ref[i, 4:, :3].mean(0)
    if not np.isfinite(drift).all() or np.linalg.norm(drift) > 0.155:
        return None
    observed = np.asarray(p.target)
    if p.first and p.first["score"] >= 0.68:
        now = np.array(p.first["center"])
        if np.linalg.norm(now - observed) < 0.075:
            observed = 0.60 * now + 0.40 * observed
    projected = cmd.ref[entry, wrist, :3] + r.apply(p.offset()) + drift
    reserve = 0.085 + 0.62 * p.f["width"]
    gap = float((projected - observed) @ lateral)
    if not 0.021 < gap < reserve - 0.012:
        return None
    shift = lateral * min(0.064, reserve - gap)
    t = np.arange(i, finish)
    weight = smooth((t - i) / (ready - i)) * smooth((finish - t) / (finish - end))
    cmd.ref[t, wrist, :3] += weight[:, None] * shift
    cmd.check(12)
    return {"event": "outside_arc", "tick": i, "until": end, "gap_m": gap, "shift": shift.tolist()}
