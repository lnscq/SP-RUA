"""Choose between the two flanks of a hand-sized object using an RGB silhouette."""

import numpy as np
from PIL import Image

from s2b.experience import carry, policy, recover
from s2b.experience.hardware import frame
from s2b.onboard.reflect import read
from s2b.onboard.vision import project


def extensions(c, w, h, angle, K, origin, axes, rgb):
    """Detect thin protrusions outside the fitted cylinder with the same chromaticity."""
    if min(w, h) < 0.02 or not np.isfinite([*c, w, h, angle]).all():
        return None
    u, v = frame(angle)
    z = np.linspace(-0.21, 0.28, 13)
    t = np.linspace(-1.02, 1.02, 41)
    surface = np.sqrt(np.maximum(0, 0.25 - t**2))
    pts = (
        c
        + t[None, :, None] * w * v
        + z[:, None, None] * h * np.array([0, 0, 1])
        - surface[None, :, None] * w * u
    )
    if np.min((pts - origin) @ axes[:, 2]) <= 0.12:
        return None
    uv = project(pts, K, origin, axes)
    x, y = np.rint(uv).astype(int).reshape(-1, 2).T
    if (
        x.min() < 0
        or x.max() >= rgb.shape[1]
        or y.min() < 0
        or y.max() >= rgb.shape[0]
        or np.ptp(x) < 22
        or np.ptp(y) < 7
    ):
        return None
    col = rgb[y, x].reshape(*uv.shape[:2], 3).astype(float)
    proto = np.median(col[:, abs(t) < 0.325], axis=(0, 1))
    if np.linalg.norm(proto) < 75:
        return None
    proto /= np.linalg.norm(proto)
    sat = col / (np.linalg.norm(col, axis=2, keepdims=True) + 0.01)
    match = (np.linalg.norm(sat - proto, axis=2) < 0.143) & (col.mean(2) > 45)
    sides = []
    for sign in (1, -1):
        region = match[:, (t * sign > 0.57) & (t * sign < 0.92)]
        sides.append(float(region.any(1).mean()) if region.mean() > 0.13 else 0.0)
    return sides


def free_side(packet, runner, horizon):
    p = runner.policy
    if not isinstance(p, recover.Recovery) or p.f["role"] != "level":
        return None
    f = p.f
    data = read(packet / "observation.json")
    votes = []
    for fr in data["frames"]:
        score = extensions(
            np.asarray(f["center"]),
            f["width"],
            f["height"],
            f["angle"],
            np.asarray(data["intrinsic"]),
            np.asarray(fr["origin"]),
            np.asarray(fr["axes"]),
            np.asarray(Image.open(packet / fr["image"]).convert("RGB")),
        )
        if score is not None:
            votes.append(score)
    blocked = [s[p.h] > 0.64 and s[1 - p.h] < 0.26 for s in votes]
    conflict = any(s[1 - p.h] > 0.64 for s in votes)
    if sum(blocked) < 2 or conflict:
        return None
    k = dict(p.k, portable=False, hand=-p.s)
    cmd = carry.make(f, k)
    if len(cmd.ref) > horizon:
        raise ValueError("insufficient time to change approach hand")
    other = recover.Recovery(cmd, f, k, p.options)
    if other.h == p.h:
        raise ValueError("no alternative hand")
    return policy.Runner(cmd, other), {
        "tick": 0,
        "event": "free_flank",
        "observations": votes,
        "hand": ("left", "right")[other.h],
    }
