"""Reusable geometry from the active camera. There is deliberately no benchmark taxonomy here."""

import argparse
import re

import cv2
import numpy as np

from s2b.agent import save
from s2b.onboard.vision import View, expand, normal, pixel_box, project

from . import hardware, rectangles, workpieces

FAILURES = (
    ValueError,
    TypeError,
    IndexError,
    KeyError,
    np.linalg.LinAlgError,
    cv2.error,
    ZeroDivisionError,
    OverflowError,
)


def extended(view, b):
    """A truncated rim may appear diagonal in image space. Compare to the visible support axes."""
    guess = None
    try:
        guess = rectangles.horizontal(view, b)
    except ValueError:
        pass
    contact = view.xyz[view.mask(b)]
    if len(contact) < 100:
        raise ValueError("insufficient extended load observations")
    if b[3] < 0.96 * len(view.rgb) and guess and guess["score"] > 0.48:
        return guess
    dim = rectangles.tiers(contact, 0.135, 1.23)
    if not dim:
        raise ValueError("no elevated support")
    height, pts = dim[0]
    center = np.median(pts, 0)
    angle = np.arctan2(center[1], center[0])
    aligned = normal(view, expand(b, 70, 170), center, height)
    choices = [angle, aligned]
    if guess is not None:
        choices.append(guess["angle"])
    options = []
    for a in choices:
        if abs(a - angle) > 0.56:
            continue
        u, v = hardware.frame(a)
        close = pts[(abs((pts - center) @ u) < 0.27) & (abs((pts - center) @ v) < 0.31)]
        if len(close) < 50:
            continue
        lo, hi = np.percentile(close @ u, [2, 98])
        l, r = np.percentile(close @ v, [2, 98])
        c = 0.5 * (lo + hi) * u + 0.5 * (l + r) * v
        prior = np.r_[c[:2], height, a, hi - lo, r - l]
        vec, score = rectangles.fit(view.rgb, view.K, view.o, view.axes, prior)
        if 0.112 < vec[4] < 0.63 and 0.13 < vec[5] < 0.58:
            options.append((score, vec))
    if not options:
        if guess:
            return guess
        raise ValueError("no coherent rim")
    score, vec = max(options, key=lambda q: q[0])
    if guess and guess["score"] > score - 0.05 and abs(guess["angle"] - angle) < 0.51:
        return guess
    base = guess["support"] if guess and guess["support"] < vec[2] else 0.0
    return dict(
        center=vec[:3].tolist(),
        width=float(vec[5]),
        depth=float(vec[4]),
        angle=float(vec[3]),
        height=float(vec[2] - base),
        support=base,
        ears=[],
        score=score,
        box=b.tolist(),
    )


def plane(view, b, base):
    """Detect the visible planar cover of a deep receiver. Only use cues at the top of its ROI."""
    x, y, r, t = b
    b2 = np.array([x + 0.025 * (r - x), y, r - 0.025 * (r - x), y + 0.65 * (t - y)])
    near = view.xyz[view.mask(b2)]
    support = rectangles.tiers(near, 0.14, base - 0.12, min_count=105)
    if not support:
        raise ValueError("hidden receptacle")
    z, p = support[0]
    center = np.median(p, 0)
    uv = project(p, view.K, view.o, view.axes)
    roi = expand(np.percentile(uv, [1, 99], axis=0).ravel(), 6, 10)
    a = normal(view, roi, center, z)
    u, v = hardware.frame(a)
    fwd = p @ u
    lat = p @ v
    near, far = np.percentile(fwd, [3, 97])
    left, right = np.percentile(lat, [3, 97])
    c = (near + far) * 0.5 * u + 0.5 * (right + left) * v + [0, 0, z]
    d = far - near
    w = right - left
    if not (0.08 < d < 0.81 and 0.09 < w < 0.8):
        raise ValueError("implausible opening")
    # Occupancy of the top plane around the middle compared to its perimeter.
    xy = np.stack([(fwd - near) / d, (lat - left) / w], 1)
    grid = np.histogram2d(*xy.T, bins=18, range=[[0, 1], [0, 1]])[0]
    fill = float((grid[4:-4, 4:-4] > 2).mean())
    return dict(
        center=c.tolist(),
        angle=float(a),
        depth=float(d),
        width=float(w),
        fill=fill,
        closed=bool(fill > 0.64 and len(p) > 2100 and d * w > 0.037),
        pixels=int(len(p)),
    )


def pickup(view, text, sem, moves):
    first = moves[0] if moves else {}
    item = first.get("box") or sem.get("box")
    b = pixel_box(item, view.rgb.shape)
    role = workpieces.relation(text)
    receive = first.get("goal") or sem.get("goal")
    f = None
    try:
        f = workpieces.compact(view, text, sem, moves)
    except FAILURES:
        pass
    if f and 0.022 < f["width"] < 0.105 and 0.055 < f["height"] < 0.36:
        c = np.asarray(f["center"])
        g = np.asarray(f["goal"])
        if f["support"] < 0.25:
            if role == "lift":
                return "low", f
        elif role == "level" and abs(c[2] - g[2]) > 0.09 and np.linalg.norm(g[:2] - c[:2]) < 0.47:
            return "pinch", f
        elif role == "drop" and receive:
            if g[2] < f["support"] - 0.14 or np.linalg.norm(g[:2] - c[:2]) > 0.56:
                try:
                    lid = plane(view, pixel_box(receive, view.rgb.shape), f["support"])
                    f["receiver"] = lid
                    if lid["closed"]:
                        f["goal"] = lid["center"]
                        return "covered", f
                except FAILURES:
                    pass
            if np.linalg.norm(g[:2] - c[:2]) < 0.91 and g[2] > 0.28:
                return "pinch", f
    # Estimate broad contacts by metric size before choosing hands. Grip labels from the VLM are proposals.
    if b[2] - b[0] < 28 or role == "drop":
        raise ValueError("unsupported small contact")
    f = extended(view, b)
    c = np.array(f["center"])
    if f["width"] < 0.145 or f["depth"] < 0.132:
        raise ValueError("underconstrained two-sided grip")
    if role == "level" and f["width"] < 0.18:
        raise ValueError("too small for a bilateral lift")
    if role == "level":
        up = bool(re.search(r"\b(above|upper|higher)\b", text.lower()))
        try:
            g = workpieces.nearby_level(view, None, f, up)
            g[:2] = c[:2]
            a = f["angle"]
        except ValueError:
            g, a = rectangles.receiver(view, pixel_box(receive, view.rgb.shape), f, role)
    elif role == "place":
        g, a = rectangles.receiver(view, pixel_box(receive, view.rgb.shape), f, role)
    else:
        g = c.copy()
        g[2] += 0.30
        a = f["angle"]
        if "carry" in text.lower():
            role = "carry"
    f.update(action="carry", tool="both", goal=g.tolist(), role=role, angle_goal=float(a))
    return "wide", f


def perceive(view, text, sem, moves):
    op = hardware.mechanism(text, sem, moves)
    if op:
        return op, hardware.sense(view, op, sem, moves)
    if workpieces.candidate(text, sem, moves):
        return pickup(view, text, sem, moves)
    return None, None


def collect(i, v):
    from .fixtures import read_plan
    from .shifts import folder

    root = folder(i, v)
    text, sem, moves = read_plan(root)
    if not (workpieces.candidate(text, sem, moves) or hardware.mechanism(text, sem, moves)):
        return None
    try:
        op, f = perceive(View(root / "input"), text, sem, moves)
        if not op:
            return None
        return dict(i=i, v=v, op=op, features=f)
    except FAILURES as exc:
        return dict(i=i, v=v, op="unresolved", error=str(exc))


if __name__ == "__main__":
    from .practice import parallel
    from .resets import TRAIN, ids
    from .shifts import training_starts

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=15)
    p.add_argument("--dest", default="perception")
    a = p.parse_args()
    todo = [(i, 0) for i in ids("train") + ids("dev")] + [(i, v) for v in (1, 2) for i in training_starts()]
    observations = [r for r in parallel(collect, todo, a.workers) if r]
    save(TRAIN / (a.dest + ".json"), observations)
    from collections import Counter

    for v in [0, 1, 2]:
        print(v, Counter(q["op"] for q in observations if q["v"] == v))
