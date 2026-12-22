"""Fit extended grasp faces using horizontal rims, support surfaces and left-eye parallax."""

import argparse
import re

import cv2
import numpy as np

from s2b.agent import save
from s2b.onboard.vision import View, expand, mode, normal, pixel_box, project

from .contour import edges
from .hardware import frame
from .workpieces import candidate, relation


def request(text, sem, moves):
    if not candidate(text, sem, moves):
        return False
    words = text.lower()
    noun = r"(?:box|crate|stool|seat|chair|basket|tray|bin|tote|carton|case|rack|container|cooler)"
    primary = re.split(r"\b(?:then|into|onto|in|from|to|on|off)\b", words, maxsplit=1)[0]
    part = moves[0].get("part", "") if moves else ""
    return bool(re.search(r"\b" + noun + r"\b", primary)) or (
        bool(re.search(r"\b" + noun + r"\b", part)) and "object" in primary and "box" not in words
    )


def tiers(xyz, lower=0.13, upper=1.28, min_count=42):
    pts = xyz[(xyz[:, 2] > lower) & (xyz[:, 2] < upper)]
    levels = []
    for _ in range(7):
        if len(pts) < min_count:
            break
        z = mode(pts[:, 2])
        mask = abs(pts[:, 2] - z) < 0.023
        if mask.sum() < min_count:
            break
        levels.append((z, pts[mask]))
        pts = pts[np.abs(pts[:, 2] - z) > 0.048]
    return levels


def contour(params):
    """Four sides of an axis-aligned or tilted rectangle in a horizontal plane."""
    x, y, z, theta, d, w = np.asarray(params).T[:, :, None]
    t = np.linspace(-0.48, 0.48, 22)
    row = np.full_like(t, 0.5)
    f = d * np.r_[-row, row, t, t][None, :]
    s = w * np.r_[t, t, -row, row][None, :]
    return np.stack(
        [
            x + np.cos(theta) * f - np.sin(theta) * s,
            y + np.sin(theta) * f + np.cos(theta) * s,
            np.broadcast_to(z, f.shape),
        ],
        2,
    )


def fit(rgb, K, origin, axes, prior, dist=None, span=0.054):
    if dist is None:
        dist = edges(rgb)

    def evaluate(candidates, sigma):
        p = project(contour(candidates), K, origin, axes)
        vals = cv2.remap(
            dist,
            p.astype(np.float32),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=80.0,
        )
        sides = np.exp(-(vals**2) / sigma**2).reshape(len(vals), 4, -1).mean(2)
        scores = 0.8 * sides.mean(1) + 0.20 * np.median(sides, 1)
        diff = (candidates - prior) / [span, span, 0.023, 0.10, 0.07, 0.062]
        scores -= 0.019 * np.sum(diff**2, 1)
        scores[(candidates[:, 4:] < 0.085).any(1)] = -2
        return scores

    centers = np.asarray(prior)[None, :]
    for ratio, sigma in [(1.0, 4.8), (0.46, 2.6), (0.21, 1.85), (0.095, 1.24), (0.043, 1.0)]:
        # First match the centre, then fit extent and orientation around the strongest hypotheses.
        for block in ((0, 1, 3), (2, 4, 5)):
            axes_grid = [np.linspace(-1, 1, 5 if j in (0, 1) else 3) for j in block]
            grid = np.stack(np.meshgrid(*axes_grid), -1).reshape(-1, 3)
            variations = np.zeros((len(grid), 6))
            variations[:, block] = grid
            options = (
                centers[:, None, :]
                + (variations * [span, span, 0.012, 0.060, 0.043, 0.042] * ratio)[None, :, :]
            )
            candidate = options.reshape(-1, 6)
            score = evaluate(candidate, sigma)
            indices = np.argsort(-score, kind="stable")[:10]
            centers = candidate[indices]
    return centers[0], float(score[indices[0]])


def horizontal(view, b):
    pts = view.xyz[view.mask(b)]
    zlist = tiers(pts)
    if not zlist:
        raise ValueError("no elevated surface")
    top_count = max(len(p) for z, p in zlist)
    dist = edges(view.rgb)
    choices = []
    for z, p in zlist:
        if len(p) < top_count * 0.21:
            continue
        mid = np.median(p, 0)
        uv = project(p, view.K, view.o, view.axes)
        roi = expand(np.percentile(uv, [2, 98], axis=0).ravel(), 6, 5)
        a = normal(view, roi, mid, z)
        if abs(a) > 1.12:
            a = float(np.arctan2(mid[1], mid[0]))
        u, v = frame(a)
        p = p[(abs((p - mid) @ u) < 0.31) & (abs((p - mid) @ v) < 0.35)]
        if len(p) < 40:
            continue
        lo, hi = np.percentile(p @ u, [3, 97])
        l, r = np.percentile(p @ v, [3, 97])
        c = 0.5 * (lo + hi) * u + 0.5 * (l + r) * v
        if hi - lo < 0.1 or r - l < 0.10:
            continue
        prior = np.r_[c[:2], z, a, hi - lo, r - l]
        result, quality = fit(view.rgb, view.K, view.o, view.axes, prior, dist)
        if not (0.105 < result[4] < 0.59 and 0.125 < result[5] < 0.58):
            continue
        rank = quality + 0.205 * len(p) / top_count + 0.34 * z
        choices.append((rank, result, quality))
    if not choices:
        raise ValueError("rim not observed")
    _, best, quality = max(choices, key=lambda row: row[0])
    c = best[:3]
    angle, d, w = best[3:]
    u, v = frame(angle)
    front = c @ u - d / 2
    # Detect two matching protrusions just above the sides of a carrier, or a single offset back rest.
    rel = pts - c
    elevated = (rel[:, 2] > 0.049) & (rel[:, 2] < 0.29) & (np.abs(rel @ u) < d * 0.65)
    ears = []
    for sign in (1, -1):
        outer = (rel @ v) * sign
        side = pts[elevated & (outer > 0.34 * w) & (outer < 0.74 * w)]
        if len(side) < max(38, 0.005 * len(pts)):
            continue
        height = mode(side[:, 2])
        ear = side[abs(side[:, 2] - height) < 0.022]
        if len(ear) > 25:
            ears.append([float(np.median((ear - c) @ u)), float(np.median((ear - c) @ v)), height])
    # Estimate the supporting plane from visible side patches. If insufficient, use the lower face of the ROI.
    region = view.xyz[view.mask(expand(b, max(15, 0.43 * (b[2] - b[0])), 35))]
    delta = region - c
    ring = (
        (np.abs(delta @ v) > w * 0.49)
        & (np.abs(delta @ v) < w * 0.93 + 0.06)
        & (np.abs(delta @ u) < d * 0.72)
    )
    nearby = tiers(region[ring], lower=0.06, upper=c[2] - 0.054)
    base = 0.0
    if nearby:
        level, plane = nearby[0]
        if len(plane) > max(80, ring.sum() * 0.115) and c[2] - level < 0.42:
            base = level
    if base == 0 and c[2] > 0.50:
        mask = (abs(rel @ v) < w * 0.41) & (np.abs(pts @ u - front) < 0.045) & (pts[:, 2] < c[2] - 0.034)
        low = float(np.percentile(pts[mask, 2], 6)) if mask.sum() > 60 else c[2] - 0.15
        base = float(np.clip(low, c[2] - 0.34, c[2] - 0.065))
    return dict(
        center=c.tolist(),
        width=float(w),
        depth=float(d),
        angle=float(angle),
        support=float(base),
        height=float(c[2] - base),
        ears=ears,
        box=b.tolist(),
        score=quality,
    )


def receiver(view, box, feature, role):
    c = np.array(feature["center"])
    if box is None:
        raise ValueError("missing receiving plane")
    cloud = view.xyz[view.mask(box)]
    surfaces = tiers(cloud, 0.085, c[2] - 0.10 if role == "level" else 1.27)
    if not surfaces:
        raise ValueError("no landing region")
    for z, p in surfaces:
        if len(p) < 80 or np.ptp(p[:, 1]) < 0.13:
            continue
        mid = np.median(p, axis=0)
        angle = normal(view, box, mid, z)
        u, v = frame(angle)
        near, far = np.percentile(p @ u, [7, 93])
        left, right = np.percentile(p @ v, [8, 92])
        if role == "level":
            goal = c.copy()
            goal[2] = z
        else:
            goal = (near + min(0.5 * (far - near), feature["depth"] * 0.5 + 0.078)) * u + 0.5 * (
                left + right
            ) * v
            goal[2] = z
        return goal, float(angle)
    raise ValueError("narrow landing region")


def detect(view, text, sem, moves):
    if not request(text, sem, moves):
        raise ValueError("does not request an extended load")
    move = moves[0] if moves else {}
    picked = move.get("box") or sem.get("box")
    goal = move.get("goal") or sem.get("goal")
    b = pixel_box(picked, view.rgb.shape)
    box = horizontal(view, b)
    role = relation(text)
    if "carry" in text.lower() and goal is None:
        role = "carry"
    if role in ("place", "level", "drop"):
        destination, a = receiver(view, pixel_box(goal, view.rgb.shape), box, role)
    else:
        destination = np.array(box["center"])
        destination[2] += 0.30
        a = box["angle"]
    box.update(action="carry", tool="both", goal=destination.tolist(), role=role, angle_goal=float(a))
    return box


def collect(i):
    from .fixtures import read_plan
    from .probe import initial

    root = initial(i)
    text, sem, moves = read_plan(root)
    if not request(text, sem, moves):
        return None
    try:
        return dict(i=i, features=detect(View(root / "input"), text, sem, moves))
    except (ValueError, np.linalg.LinAlgError, IndexError) as exc:
        return dict(i=i, error=str(exc))


if __name__ == "__main__":
    from .practice import parallel
    from .resets import TRAIN, ids

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--dest", default="wide")
    a = p.parse_args()
    rows = [r for r in parallel(collect, [(i,) for i in ids("train") + ids("dev")], a.workers) if r]
    save(TRAIN / (a.dest + ".json"), rows)
    for r in rows:
        f = r.get("features")
        if not f:
            print(r)
            continue
        print(
            r["i"],
            f["role"],
            np.round(
                np.r_[
                    f["center"],
                    f["angle"],
                    f["depth"],
                    f["width"],
                    f["support"],
                    f["goal"],
                    f["angle_goal"],
                    f["score"],
                ],
                2,
            ),
            np.round(f["ears"], 2).flatten(),
        )
