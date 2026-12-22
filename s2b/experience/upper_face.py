"""Check a compact salient upper surface from two calibrated poses before moving toward it."""

import cv2
import numpy as np

from s2b.onboard.vision import bearing


def observe(f, rgb, K, o, a):
    z = f["support"] + f["height"]
    expected = np.r_[f["center"][:2], z]
    depth = (expected - o) @ a[:, 2]
    if depth < 0.18 or o[2] - z < 0.19:
        return None
    scale = K[0, 0] / depth
    diameter = f["width"] * scale
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    options = []
    for gate in (95, 147):
        mask = (hsv[:, :, 1] > gate) & (hsv[:, :, 2] > 23)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
        for j, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if not (area > 27 and area > 0.49 * w * h and min(w, h) > 0.47 * max(w, h)):
                continue
            span = max(w, h) / max(1, diameter)
            if span < 0.31 or span > 1.44:
                continue
            uv = centers[j]
            ray = bearing(uv, K, a)[0]
            if ray[2] > -0.21:
                continue
            point = o + ray * ((z - o[2]) / ray[2])
            dist = float(np.linalg.norm(point - expected))
            if dist > 0.093:
                continue
            compact = float(min(h, w) / max(w, h))
            score = 0.44 * compact + 0.4 * area / (w * h) + 0.16 * np.exp(-dist / 0.045)
            options.append(
                dict(
                    center=point.tolist(),
                    pixels=int(area),
                    uv=uv.tolist(),
                    width=float(max(w, h) / scale),
                    rating=float(score),
                    distance=dist,
                )
            )
    return max(options, key=lambda d: d["rating"]) if options else None


def combine(first, second):
    if first and second and min(first["rating"], second["rating"]) > 0.53:
        a, b = np.array(first["center"]), np.array(second["center"])
        if np.linalg.norm(a - b) < 0.034 and abs(first["width"] - second["width"]) < 0.023:
            return 0.4 * a + 0.6 * b
    return None
