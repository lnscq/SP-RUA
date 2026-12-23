"""Separate an isolated jam from a carried object before starting a transfer."""

from copy import deepcopy

import numpy as np

from s2b.experience import recover
from s2b.experience.coupling import at
from s2b.subgoal import motion


def obstruction(samples):
    """Reject a lone finger stop. Two consecutive frames of image evidence are checked separately."""
    if len(samples) < 10:
        return None
    errors = np.asarray(samples)
    if errors.shape[1:] != (6,) or not np.isfinite(errors).all():
        return None
    long = errors[:, 2:]
    held = np.quantile(long, 0.2, axis=0) > 0.055
    free = np.quantile(np.abs(long), 0.8, axis=0) < 0.016
    thumb = np.abs(errors[:, 0])
    if held.sum() == 1 and free.sum() == 3 and np.quantile(thumb, 0.8) < 0.085:
        return ("index", "middle", "ring", "little")[int(held.argmax())]
    if free.all() and np.quantile(thumb, 0.2) > 0.016:
        return "thumb"
    return None


def still_at_source(f, before, now):
    if not (before and now):
        return False
    centers = np.array([before["center"], now["center"]])
    quality = min(before["score"], now["score"])
    if not np.isfinite(centers).all() or not (0.64 <= quality <= 1):
        return False
    separation = np.linalg.norm(centers[1] - centers[0])
    displacement = centers.mean(0) - f["center"]
    return bool(
        separation < min(0.019, 0.21 * f["width"])
        and np.linalg.norm(displacement[:2]) < min(0.096, 0.93 * f["width"])
        and np.abs(displacement[2]) < min(0.015, 0.12 * f["height"])
    )


def conflict(policy, samples, first, odom, lens, rgb):
    if not isinstance(policy, recover.Recovery) or policy.stopped:
        return None
    digit = obstruction(samples)
    if digit is None or not first:
        return None
    f = dict(policy.f, center=policy.target.tolist())
    second = motion.observe(f, odom, lens, rgb, 0.055)
    if not still_at_source(f, first, second):
        return None
    return {
        "isolated_resistance": digit,
        "source_motion_mm": round(1000 * np.linalg.norm(np.subtract(first["center"], second["center"]))),
        "contour_confidence": round(min(first["score"], second["score"]), 3),
        "transfer_blocked": "No opposed grasp. Two images still match the target at the original support.",
    }


def retry(base, i, horizon):
    """Reuse a common prefix and require fresh agreement after withdrawing. Never fabricate encoder history."""
    if base.policy.retry or base.policy.stopped or not motion.stable(base.cmd, i):
        return None
    if len(base.cmd.ref) + i + recover.OPEN - at(base.cmd, "inspect") > horizon:
        return None
    nxt = deepcopy(base)
    p = nxt.policy
    p.retry = True
    p.options = dict(p.options, confidence=0.68, forward=0.38, inward=0.14, height=0.36)
    recover.restart(nxt.cmd, i)
    p.observe(nxt.cmd)
    p.looks.add(at(nxt.cmd, "inspect") - 13)
    p.changes.append({"tick": i, "event": "withdraw_reobserve", "shifted_lift": at(nxt.cmd, "lift")})
    return nxt
