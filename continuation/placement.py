"""Shape the carried hand's approach above a measured support, while the grip is still closed."""

import numpy as np

from s2b.curves import rot, smooth
from s2b.experience.coupling import at
from s2b.experience.recover import signal
from s2b.model import DT


def raised_surface(cmd, i, p, odom):
    """Limit the rise along an insertion. Apply only after the agent has allowed a loaded transfer."""
    if (
        p.f.get("role") != "level"
        or "insert" not in cmd.phases
        or i != at(cmd, "lift")
        or signal(p.samples)[0] != "loaded"
        or p.stopped
    ):
        return None
    f = p.f
    g = np.asarray(f["goal"])
    lift = g[2] - f["support"]
    if lift <= f["height"] * 0.5 or not np.isfinite(g).all():
        return None
    j = p.h + 2
    begin, over, end, withdraw = (at(cmd, k) for k in ("transport", "insert", "position", "withdraw"))
    if not i < begin < over < end < withdraw or over - begin < 28:
        return None
    # The existing transfer rises to the receiver and only then descends.
    # Reduce its vertical reserve as the hand extends. Do not lower in front of the lip.
    target = g[2] + 0.5 * f["height"]
    wrist = cmd.ref[over, j]
    tip = wrist[:3] + rot(wrist[3:]).apply(p.offset())
    current = odom.poses[j]
    site = current[:3] + rot(current[3:]).apply(p.offset())
    clearance = max(0.018, 0.40 * f["width"])
    if site[2] < f["support"] + 0.25 * f["height"] or not np.isfinite(site).all():
        return None
    lower = np.clip(tip[2] - target - clearance - 0.025, 0.0, 0.083)
    if lower < 0.012:
        return None
    t = np.arange(begin, len(cmd.ref))
    u = (t - begin) / (over - begin)
    # Bound the peak vertical correction rate, and fade it only after release.
    ramp = smooth((u - 0.24) / max(0.48, 2.25 * lower / (0.37 * (over - begin) * DT)))
    # Preserve clearance of a tilted bottom edge while traversing the lip.
    # Reserve up to one third of a diameter, then settle after insertion.
    rim = min(0.35 * f["width"], 0.23 * f["height"], 0.42 * lower)
    weight = smooth((withdraw - t) / max(1, withdraw - at(cmd, "release")))
    descent = (lower - rim) * ramp + rim * smooth((t - over) / max(1, end - over))
    cmd.ref[begin:, j, 2] -= descent * weight
    cmd.check(12)
    return {
        "tick": i,
        "event": "approach_surface",
        "lower_m": float(lower),
        "edge_reserve_m": float(rim),
        "clearance_m": float(clearance),
        "estimated_z": float(site[2]),
        "landing_z": float(target),
        "entry": begin,
        "reach": over,
    }
