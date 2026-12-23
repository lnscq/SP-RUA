"""Use a compact chromatic landmark at the top of a tall grasp envelope to check contour drift."""

import cv2
import numpy as np

from s2b.curves import rot, smooth
from s2b.experience.coupling import at
from s2b.experience.sensitivity import cap, lag
from s2b.onboard.vision import bearing, project


def locate(rgb, K, o, axes, f):
    """Return a top-centre fix when only one small, distinct colour patch fits the projection."""
    c = np.asarray(f["center"], dtype=float).copy()
    c[2] = f["support"] + f["height"]
    d = (c - o) @ axes[:, 2]
    if d < 0.16 or o[2] < c[2] + 0.10 or f["height"] < 2.7 * f["width"]:
        return None
    uv = project(c, K, o, axes)
    diameter = K[0, 0] * f["width"] / d
    if diameter < 13 or diameter > 130:
        return None
    h, s, v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16).transpose(2, 0, 1)
    mask = ((s > 155) & (v > 92)).astype(np.uint8)
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    matches = []
    for j in range(1, n):
        x, y, w, t, area = stats[j]
        if (
            x < 1
            or y < 1
            or x + w >= rgb.shape[1] - 1
            or y + t >= len(rgb) - 1
            or area < max(26, 0.026 * diameter**2)
            or area < 0.45 * w * t
            or not 0.23 * diameter < max(w, t) < 0.98 * diameter
            or min(w, t) < 0.44 * max(w, t)
            or np.linalg.norm(centres[j] - uv) > 2.65 * diameter
        ):
            continue
        match = labels == j
        color = h[match]
        hue = int(np.bincount(color, minlength=180).argmax())
        if (abs((color - hue + 90) % 180 - 90) < 12).mean() < 0.75:
            continue
        xy = np.column_stack(np.where(match))[:, ::-1]
        values = v[match]
        bright = values >= np.median(values)
        ray = bearing(np.mean(xy[bright], axis=0), K, axes)[0]
        if ray[2] > -0.155:
            continue
        position = o + ray * ((c[2] - o[2]) / ray[2])
        if np.linalg.norm(position - c) > min(0.127, 1.88 * f["width"]):
            continue
        position[2] = f["center"][2]
        matches.append((position, hue))
    return matches[0] if len(matches) == 1 else None


def agreed(first, second):
    if first is None or second is None:
        return None
    a, h = first
    b, g = second
    if abs((h - g + 90) % 180 - 90) > 10 or not np.linalg.norm(a - b) < 0.022:
        return None
    return (a + b) * 0.5


def prepare(cmd, i, p, odom, fix):
    """Update the side corridor before extending the palm. Preserve all completed references."""
    if fix is None or p.stopped or p.retry:
        return None
    err = fix - p.target
    dist = np.linalg.norm(err[:2])
    if not dist < 0.116:
        return None
    if dist <= 0.50 * p.f["width"]:
        # With a consistent landmark but no initial discrepancy, guard only
        # against a later jump of the contour as the hand obscures the object.
        p.monitored_top = fix
        return None
    outside, check, reach = (at(cmd, phase) for phase in ("outside", "inspect", "surround"))
    if outside - i < 42 or reach - check < 25:
        return None
    wrist = p.h + 2
    r = rot(cmd.ref[outside, wrist, 3:])
    side = r.apply([0.0, float(p.s), 0.0])
    side[2] = 0
    side /= np.linalg.norm(side)
    drift = (odom.poses[4:, :3] - cmd.ref[i, 4:, :3]).mean(0)
    if not np.linalg.norm(drift) < 0.15:
        return None
    point = cmd.ref[outside, wrist, :3] + r.apply(p.offset()) + drift
    gap = (point - fix) @ side
    arc = side * np.clip(0.091 + 0.74 * p.f["width"] - gap, -0.02, 0.083)
    # Guide the open hand past the near edge. Move towards the cylinder only after inspection.
    advance = (err @ r.apply([1.0, 0.0, 0.0])) * r.apply([1.0, 0.0, 0.0])
    advance[2] = 0
    arc = cap(arc + advance, min(0.111, 0.28 * (outside - i) / 50 / 2.25))
    t = np.arange(i, reach)
    weight = smooth((t - i) / (outside - i)) * smooth((reach - t) / (reach - check))
    cmd.ref[t, wrist, :3] += weight[:, None] * arc
    p.top_fix = fix
    return {
        "event": "reserve_arc",
        "tick": i,
        "until": check,
        "estimate": fix.tolist(),
        "shift": arc.tolist(),
    }


def aim(cmd, i, p, odom, q):
    if (
        hasattr(p, "monitored_top")
        and not p.stopped
        and not p.retry
        and i == at(cmd, "inspect")
        and np.linalg.norm(p.monitored_top - p.target) > 0.50 * p.f["width"]
    ):
        p.top_fix = p.monitored_top
    if (
        not hasattr(p, "top_fix")
        or p.retry
        or p.stopped
        or i != at(cmd, "inspect")
        or lag(q, cmd.fingers[i], p.h) > 0.004
    ):
        return None
    wrist = 2 + p.h
    w = odom.poses[wrist]
    r = rot(w[3:])
    end = at(cmd, "surround")
    estimate = w[:3] + r.apply(p.offset()) + cmd.ref[end, wrist, :3] - cmd.ref[i, wrist, :3]
    target = p.top_fix + r.apply([0.004, p.s * 0.06 * p.f["width"], 0.0])
    change = target - estimate
    change[2] = 0
    if not np.linalg.norm(change) < 0.130:
        return None
    shift = cap(change, 0.105)
    p.shift(cmd, i, end, shift)
    p.target = p.top_fix.copy()
    cmd.check(12)
    return {"event": "aim_from_top", "tick": i, "shift": shift.tolist(), "estimate": p.target.tolist()}
