"""Validate broad push contacts against a vertical plane in the current motion-stereo packet."""

from copy import deepcopy

import numpy as np

from s2b.experience import policy
from s2b.onboard.vision import View


def plane(points):
    """Robust total least squares on horizontal slices of a broad vertical surface."""
    p = np.asarray(points)
    p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > 0.28) & (p[:, 2] < 1.32)]
    if len(p) < 900:
        raise ValueError("insufficient visible panel")
    sample = p[:: max(1, len(p) // 5500)]
    xy = sample[:, :2]
    # A few points on hands and frame corners can rotate the first principal component.
    # Keep the most strongly supported plane, then refine the normal on its inliers.
    angles = np.linspace(-1.59, 1.59, 129)
    norms = np.stack([np.cos(angles), np.sin(angles)])
    depth = xy @ norms
    error = abs(depth - np.median(depth, axis=0))
    j = np.argmax((error < 0.023).sum(0))
    keep = error[:, j] < 0.033
    for _ in range(3):
        if keep.mean() < 0.57:
            raise ValueError("no dominant vertical plane")
        normal = np.linalg.eigh(np.cov(xy[keep].T))[1][:, 0]
        distance = float(np.median(xy[keep] @ normal))
        if distance < 0:
            normal, distance = -normal, -distance
        keep = abs(xy @ normal - distance) < 0.024
    yaw = float(np.arctan2(normal[1], normal[0]))
    if not 0.37 < distance < 1.7 or abs(yaw) > 1.66 or keep.mean() < 0.68:
        raise ValueError("unreachable or ambiguous plane")
    side = np.array([-normal[1], normal[0]])
    offset = xy[keep] @ side
    u, v = np.percentile(offset, [3, 97])
    lo, hi = np.percentile(sample[keep, 2], [3, 97])
    if (v - u) < 0.31 or hi - lo < 0.44:
        raise ValueError("narrow or low fixture")
    # Require a connected face spanning several heights. A pair of rails is not a panel.
    bins = np.histogram2d(offset, sample[keep, 2], bins=(6, 7), range=((u, v), (lo, hi)))[0]
    if (bins >= 4).mean() < 0.60:
        raise ValueError("fragmented contact area")
    half = min(0.175, 0.42 * (v - u))
    along = np.clip(np.median(offset), u + half, v - half)
    z = np.clip(hi - 0.07, 0.83, 1.07)
    center = np.r_[distance * normal + along * side, z]
    return center, yaw, float(keep.mean()), float(v - u)


def correct(packet, record, bank, memory, horizon):
    """Retain the original action if the proposed palm point agrees with the surface."""
    if record["program"] != "push" or record["route"] != "relative" or len(record["features"]) != 1:
        return None
    saved = deepcopy(record)
    f = saved["features"][0]
    if f.get("goal") is not None or f.get("action") != "push" or f.get("tool") != "both":
        return None
    view = View(packet)
    c, yaw, ratio, span = plane(view.xyz[view.mask(f["box"])])
    normal = np.array([np.cos(yaw), np.sin(yaw)])
    deviation = float(np.abs((c[:2] - f["center"][:2]) @ normal))
    gap = float(np.arccos(np.clip(np.cos(yaw - f["angle"]), -1, 1)))
    if deviation < 0.10 and gap < 0.34:
        return None
    f.update(center=c.tolist(), angle=yaw)
    candidate = policy.compile_program(saved, bank, memory)
    candidate.cmd.check(12)
    if len(candidate.cmd.ref) > horizon:
        raise ValueError("not enough time to turn and push")
    info = {
        "tick": 0,
        "event": "panel_normal",
        "angle_change_rad": gap,
        "old_depth_error_m": deviation,
        "visible_span_m": span,
        "inliers": ratio,
    }
    return candidate, saved, info
