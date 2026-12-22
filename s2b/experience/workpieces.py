"""Infer a compact grasp, its supporting plane and visible landing region from the active RGB scan."""

import argparse
import re

import cv2
import numpy as np

from s2b.agent import save
from s2b.onboard.vision import View, expand, mode, normal, pixel_box, project

from .contour import object_fit
from .hardware import frame


def candidate(instruction, semantic, moves):
    """Only one acquisition and one transfer. Leave compound or hidden mechanisms to other memories."""
    words = instruction.lower()
    if not re.match(r"^(pick up|lift|move|put|carry|take)\b", words):
        return False
    if len(re.findall(r"\bthen\b", words)) > 1 or "close" in words or "open" in words:
        return False
    return True


def prominent(z):
    if len(z) < 24:
        raise ValueError("too few disparities")
    return mode(z, 0.008)


def support(view, box):
    ex = expand(box, max(20, 0.46 * (box[2] - box[0])), 24)
    ring = view.mask(ex) & ~view.mask(box)
    pts = view.xyz[ring]
    near = pts[(pts[:, 2] > 0.12) & (pts[:, 2] < 1.25)]
    z = near[:, 2] if len(near) > 0.17 * len(pts) else pts[:, 2]
    return max(0.0, prominent(z))


def alternatives(view, excluded):
    """Discover other isolated elevated components if both VLM queries picked the receptacle."""
    ground = support(view, excluded)
    points = view.xyz
    mask = (
        (points[:, 2] > ground + 0.024) & (points[:, 2] < ground + 0.39) & ~view.mask(expand(excluded, 3, 5))
    )
    elevated = np.zeros(view.rgb.shape[:2], np.uint8)
    coords = np.rint(view.uv[mask]).astype(int)
    elevated[coords[:, 1], coords[:, 0]] = 1
    elevated = cv2.morphologyEx(elevated, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(elevated, 8)
    proposals = []
    for x, y, w, h, area in stats[1:]:
        if 6 <= w <= 80 and 11 <= h <= 155 and h > 0.94 * w and area > 0.28 * w * h:
            proposals.append((area, np.array([x - 3, y - 3, x + w + 2, y + h + 5], float)))
    return [box for _, box in sorted(proposals, key=lambda p: -p[0])[:3]]


def estimate(view, b):
    if b[2] <= b[0] + 2 or b[3] <= b[1] + 5:
        raise ValueError("empty workpiece")
    level = support(view, b)
    pts = view.xyz[view.mask(b)]
    pts = pts[(pts[:, 2] > level + 0.018) & (pts[:, 2] < level + 0.45)]
    if len(pts) < 24:
        raise ValueError("nothing above support")
    median = np.median(pts, 0)
    pts = pts[np.linalg.norm(pts[:, :2] - median[:2], axis=1) < 0.105]
    if len(pts) < 22:
        raise ValueError("no compact cluster")
    middle = np.median(pts, 0)
    z = float(np.percentile(pts[:, 2], 98) - level)
    f = np.r_[middle[:2] - view.o[:2], 0]
    f /= np.linalg.norm(f)
    side = np.array([-f[1], f[0], 0])
    lateral = pts @ side
    diameter = float(np.percentile(lateral, 96) - np.percentile(lateral, 4))
    # Require compatibility between the 3D extent and the angular width.
    px = np.linalg.norm(view.ground(b[:2], level + 0.5 * z) - view.ground([b[2], b[1]], level + 0.5 * z))
    if not (0.013 < diameter < 0.15 and 0.042 < z < 0.39 and px < 0.21):
        raise ValueError("outside compact vertical envelope")
    width = np.clip(diameter * 1.05, 0.032, 0.106)
    where = f * (np.percentile(pts @ f, 15) + 0.43 * width) + side * np.median(lateral)
    where[2] = level + z / 2
    if not 0.23 < where[0] < 2.3:
        raise ValueError("outside arm approach range")
    patch = expand(b, 125, 68)
    angle = normal(view, patch, where, level)
    if abs(angle) > 0.53:
        angle = float(np.arctan2(where[1], where[0]))
    rec = dict(
        center=where.tolist(),
        angle=float(angle),
        width=float(width),
        height=float(z),
        support=level,
        box=b.tolist(),
    )
    measured = object_fit(rec, view.rgb, view.K, view.o, view.axes, radius_xy=0.041)
    if measured["score"] > 0.39:
        rec.update(measured)
    else:
        rec.update(score=measured["score"])
    return rec


def relation(text):
    text = text.lower()
    if re.search(r"\b(?:lower|bottom|below|upper|higher|above)\b", text) and re.search(
        r"\b(?:shelf|level)\b", text
    ):
        return "level"
    if re.search(r"\b(?:into|in|inside)\b", text):
        return "drop"
    if re.search(r"\b(?:on|onto|to)\b", text):
        return "place"
    return "lift"


def nearby_level(view, box, f, want_up):
    # Find a dominant horizontal surface above/below the grasp. Some proposals include several levels.
    points = view.xyz
    lat = frame(f["angle"])[1]
    shift = points - np.array(f["center"])
    normal_axis = frame(f["angle"])[0]
    allowed = (np.abs(shift @ lat) < 0.32) & (np.abs(shift @ normal_axis) < 0.41)
    band = (shift[:, 2] > 0.12) if want_up else (shift[:, 2] < -0.17)
    usable = points[allowed & band & (points[:, 2] > 0.18) & (points[:, 2] < 1.19)]
    if len(usable) < 40:
        raise ValueError("receiving shelf not visible")
    options = []
    for _ in range(7):
        if len(usable) < 40:
            break
        level = prominent(usable[:, 2])
        flat = usable[abs(usable[:, 2] - level) < 0.025]
        if (
            len(flat) > max(90, 0.06 * len(usable))
            and np.ptp(flat @ normal_axis) > 0.12
            and np.ptp(flat @ lat) > 0.16
        ):
            options.append(
                (
                    -len(flat)
                    * np.clip(
                        (np.percentile(flat @ normal_axis, 90) - np.percentile(flat @ normal_axis, 10))
                        / 0.20,
                        0.2,
                        1.0,
                    ),
                    level,
                    flat,
                )
            )
        usable = usable[np.abs(usable[:, 2] - level) > 0.065]
    if not options:
        raise ValueError("no separate horizontal surface")
    _, level, flat = min(options, key=lambda r: r[0])
    forward = flat @ normal_axis
    x = float(np.percentile(forward, 5))
    y = float(np.median(flat @ lat))
    mid = np.asarray(f["center"]) @ lat
    dest = normal_axis * (x + np.clip(0.34 * np.ptp(forward), 0.092, 0.145)) + lat * np.clip(
        mid, y - 0.16, y + 0.16
    )
    dest[2] = level
    return dest


def receptacle(view, box, f):
    x, y, r, t = box
    pts = view.xyz[view.mask(box)]
    pts = pts[(pts[:, 2] > 0.135) & (pts[:, 2] < 1.23)]
    if len(pts) < 70:
        raise ValueError("container not located")
    upper = float(np.percentile(pts[:, 2], 91))
    # A separate lower destination can include points on the source table in the top of its box.
    top = pts[pts[:, 2] > upper - 0.032]
    if len(top) < 30:
        raise ValueError("missing rim")
    z = prominent(top[:, 2])
    flat = pts[np.abs(pts[:, 2] - z) < 0.026]
    if len(flat) < 55:
        raise ValueError("no planar boundary")
    if z < f["support"] - 0.07:
        center = np.array([np.median(flat[:, 0]), np.median(flat[:, 1]), z])
        projected = project(flat, view.K, view.o, view.axes)
        pix = np.percentile(projected, [4, 96], axis=0).mean(0)
        region = view.ground(pix, z)
        target = 0.5 * (region + center)
    else:
        target = view.ground([(x + r) / 2, y + 0.37 * (t - y)], z)
    return target


def compact(view, text, semantic, moves):
    role = relation(text)
    first = next((r for r in moves if r.get("action") == "carry"), moves[0] if moves else {})
    box = first.get("box") or semantic.get("box")
    receive = first.get("goal") or semantic.get("goal")
    dest = None if receive is None else pixel_box(receive, view.rgb.shape)
    if not box:
        raise ValueError("no visible acquisition")
    b = pixel_box(box, view.rgb.shape)
    candidates = [b]
    if dest is not None:
        overlap = np.maximum(0, np.minimum(b[2:], dest[2:]) - np.maximum(b[:2], dest[:2])).prod()
        if overlap > 0.6 * max(1, (b[2:] - b[:2]).prod()):
            candidates = alternatives(view, dest)
    for candidate_box in candidates:
        try:
            f = estimate(view, candidate_box)
            break
        except (ValueError, np.linalg.LinAlgError, IndexError):
            continue
    else:
        raise ValueError("no separable compact workpiece")
    f["role"] = role
    f["goal_box"] = dest.tolist() if dest is not None else None
    c = np.array(f["center"])
    if role == "level":
        goal = nearby_level(view, dest, f, any(k in text.lower() for k in ("upper", "higher", "above")))
    elif role == "lift":
        goal = c.copy()
        goal[2] += 0.25
    elif dest is not None:
        goal = receptacle(view, dest, f)
    else:
        raise ValueError("no visible landing area")
    if np.linalg.norm(goal - c) > 1.4:
        raise ValueError("requires a separate navigation episode")
    f.update(action="carry", tool="both", goal=goal.tolist())
    return f


def collect(i):
    from .fixtures import read_plan
    from .probe import initial

    root = initial(i)
    text, sem, moves = read_plan(root)
    if not candidate(text, sem, moves):
        return None
    try:
        return dict(i=i, features=compact(View(root / "input"), text, sem, moves))
    except (IndexError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(i=i, error=str(exc))


if __name__ == "__main__":
    from .practice import parallel
    from .resets import TRAIN, ids

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--dest", default="compact")
    a = p.parse_args()
    examples = parallel(collect, [(i,) for i in ids("train") + ids("dev")], a.workers)
    save(TRAIN / (a.dest + ".json"), [r for r in examples if r is not None])
