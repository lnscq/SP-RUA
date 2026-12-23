"""Recover a transverse grasp from an open tray using the RGB packet and camera poses."""

import cv2
import numpy as np

from s2b.experience import hardware, rectangles, workpieces
from s2b.onboard.vision import bearing, expand, mode, normal, pixel_box, project
from s2b.replan import tray


def foreground(rgb, b):
    """Yield compact high-chroma components. No prescribed hue or object identity."""
    x, y, r, d = np.rint(expand(b, 4, 4)).astype(int)
    x, y = max(0, x), max(0, y)
    patch = rgb[y:d, x:r]
    if min(patch.shape[:2]) < 10:
        return
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(float)
    magnitude = np.linalg.norm(lab[:, :, 1:] - 128, axis=-1).astype(np.uint8)
    threshold = cv2.threshold(magnitude, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    mask = (magnitude > max(36, threshold)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA]
        if not max(52, 0.045 * mask.size) < area < 0.63 * mask.size:
            continue
        cy, cx = np.where(cc == j)
        yield np.column_stack([cx + x, cy + y])


def planar_band(view, pixels, base, u, v):
    """Infer a lying cylinder's projected major/minor axes on its support plane."""
    rays = bearing(pixels, view.K, view.axes)
    if rays[:, 2].max() >= -0.24:
        raise ValueError("grazing view of tray")
    diameter = 0.06
    for _ in range(3):
        z = base + diameter * 0.5
        points = view.o + rays * ((z - view.o[2]) / rays[:, 2:3])
        xy = np.column_stack([points @ u, points @ v])
        values, axes = np.linalg.eigh(np.cov(xy.T))
        major = axes[:, 1]
        if values[1] < 2.3 * values[0] or abs(major[1]) < 0.90:
            raise ValueError("not a single transverse band")
        lo, hi = np.percentile(xy @ axes, [3, 97], axis=0)
        diameter, span = hi - lo
        if not (0.032 < diameter < 0.083 and max(0.085, 1.68 * diameter) < span < 0.32):
            raise ValueError("not supported by a one-handed underhand lift")
    x, y = axes @ ((hi + lo) / 2)
    center = u * x + v * y
    center[2] = base + diameter * 0.5
    return center, float(diameter), float(span), len(pixels)


def measurements(view, b):
    sample = view.xyz[view.mask(b)]
    if len(sample) < 120:
        raise ValueError("insufficient source parallax")
    seed = np.median(sample, axis=0)
    angle = normal(view, expand(b, 95, 95), seed, mode(sample[:, 2]))
    if abs(angle) > 1.10:
        raise ValueError("large obliquity of opening")
    u, v = hardware.frame(angle)
    scene = view.xyz[view.mask(expand(b, 68, 86))]
    scene = scene[np.abs((scene - seed) @ v) < 0.195]
    planes = []
    for h, pts in rectangles.tiers(scene, 0.25, 1.04, min_count=320):
        left, right = np.percentile(pts @ v, [5, 95])
        near, far = np.percentile(pts @ u, [5, 95])
        if right - left > 0.158 and far - near > 0.105:
            planes.append((h, pts, near, far, left, right))
    patches = list(foreground(view.rgb, b))
    for base, floor, edge, back, left, right in planes:
        if (abs(sample[:, 2] - base) < 0.025).sum() < 50:
            continue
        # The item box need only intersect its support. Find the overhang in the wider neighbourhood.
        covers = [
            (h, float(np.percentile(pts @ u, 8)))
            for h, pts, _, _, _, _ in planes
            if 0.13 < h - base < 0.29 and np.sum(abs(pts @ v - seed @ v) < 0.06) > 100
        ]
        covers = [(h, lip) for h, lip in covers if 0.093 < lip - edge < 0.54 and lip < back + 0.12]
        if not covers:
            continue
        cover, lip = min(covers)
        estimates = []
        try:
            estimates.append((*tray.profile(sample, base, cover, lip, u, v), "stereo"))
        except ValueError:
            pass
        for pixels in patches:
            try:
                estimates.append((*planar_band(view, pixels, base, u, v), "projected silhouette"))
            except ValueError:
                continue
        for center, width, span, count, source in estimates:
            uv = project(center, view.K, view.o, view.axes)
            ahead, side = center @ u, center @ v
            if (
                np.any(uv < b[:2] - 4)
                or np.any(uv > b[2:] + 4)
                or not 0.37 < ahead < 1.35
                or not edge + width * 0.57 < ahead < min(back + 0.063, lip + 0.098)
                or not left < side < right
                or cover - base - width < 0.077
            ):
                continue
            # There must be visible floor on at least one side of the proposed grasp.
            support = (np.abs((floor - center) @ u) < 0.098) & (np.abs((floor - center) @ v) < 0.145)
            if support.sum() < 100:
                continue
            yield {
                "center": center.tolist(),
                "width": width,
                "length": span,
                "support": float(base),
                "cover": float(cover),
                "lip": lip,
                "angle": float(angle),
                "box": b.tolist(),
                "feature_points": count,
                "profile": source,
                "extension": float(lip - edge),
            }


def measure(view, box, receiver):
    """Require one unique supported band and a distinct, reachable receiver."""
    b = pixel_box(box, view.rgb.shape)
    options = list(measurements(view, b))
    if not options:
        raise ValueError("no supported transverse band near open lip")
    f = options[0]
    center = np.array(f["center"])
    if any(np.linalg.norm(center - np.array(t["center"])) > 0.034 for t in options[1:]):
        raise ValueError("competing transverse observations")
    u, v = hardware.frame(f["angle"])
    r = pixel_box(receiver, view.rgb.shape)
    goal = workpieces.receptacle(view, r, {"support": f["support"]})
    if not (
        np.isfinite(goal).all()
        and 0.065 < goal[2] - f["support"] < 0.46
        and goal[2] > f["cover"] - 0.022
        and -0.22 < (goal - center) @ u < 0.30
        and abs((goal - center) @ v) < 0.38
    ):
        raise ValueError("receiver beyond available lift")
    return dict(
        f, goal=goal.tolist(), goal_box=r.tolist(), approach_side=tray.choose_side(view.xyz, center, u, v)
    )


def appearance(view, f):
    """Compact chromatic descriptor of the selected band from the original RGB packet."""
    lab = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2LAB)[:, :, 1:].astype(float) - 128
    bands = []
    for pixels in foreground(view.rgb, np.asarray(f["box"])):
        components = lab[pixels[:, 1], pixels[:, 0]]
        vector = np.median(components, axis=0)
        if np.linalg.norm(vector) > 38:
            bands.append((len(pixels), vector.tolist()))
    return max(bands)[1] if bands else None


def match(rgb, lens, odom, f):
    """Track the visible transverse band on the original support before the fingers occlude it."""
    if f.get("appearance") is None:
        return None
    signature = np.array(f["appearance"])
    strength = np.linalg.norm(signature)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1:].astype(float) - 128
    magnitude = np.linalg.norm(lab, axis=-1)
    similarity = (lab @ signature) > 0.73 * strength * magnitude
    keep = (magnitude > max(35, 0.53 * strength)) & similarity
    mask = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 9), np.uint8))
    n, cc, stats, _centres = cv2.connectedComponentsWithStats(mask)
    c = np.asarray(f["center"])
    o, a = odom.camera(lens)
    depth = (c - o) @ a[:, 2]
    if depth < 0.18 or o[2] - c[2] < 0.13:
        return None
    expected = (lens.K[0, 0] / depth) ** 2 * f["width"] * f["length"]
    u, v = hardware.frame(f["angle"])
    possible = []
    for j in range(1, n):
        if not max(40, 0.17 * expected) < stats[j, 4] < 1.7 * expected:
            continue
        y, x = np.where(cc == j)
        directions = bearing(np.column_stack([x, y]), lens.K, a)
        if directions[:, 2].max() > -0.22:
            continue
        xy = o + directions * ((c[2] - o[2]) / directions[:, 2:3])
        center = np.median(xy, axis=0)
        rel = center - c
        if abs(rel @ u) > min(0.26, f["extension"]) or abs(rel @ v) > max(0.09, 0.62 * f["length"]):
            continue
        width, span = np.ptp(np.percentile(xy @ np.stack([u, v]).T, [4, 96], axis=0), axis=0)
        if 0.37 * f["width"] < width < 1.65 * f["width"] and 0.45 * f["length"] < span < 1.44 * f["length"]:
            possible.append(center)
    return possible[0] if len(possible) == 1 else None
