"""Estimate the current contact and opening from motion stereo, not from command history."""

import numpy as np

from s2b.experience import contour, hardware, workpieces
from s2b.experience.measure import FAILURES
from s2b.onboard.vision import expand, mode, normal, pixel_box, project

from .recall import agrees, extent, normalize


def fit_upright(view, box):
    """Verify a compact, bounded object. A coarse box can include a handle or unrelated surfaces."""
    b = extent(box, view.rgb.shape)
    if min(*b[:2], *(np.array(view.rgb.shape[1::-1]) - b[2:])) < 2:
        raise ValueError("truncated contact at camera edge")
    level = workpieces.support(view, b)
    if not 0.32 < level < 1.28:
        raise ValueError("no reliable elevated source plane")
    x, y, r, t = b
    trials = []
    why = []
    for taper in (0.0, 0.12, 0.21):
        inner = expand(b, -(r - x) * taper, -(t - y) * taper * 0.4)
        try:
            item = workpieces.estimate(view, inner)
            trials.append(item)
            if item["score"] > 0.78 and item["width"] < 0.104:
                break
        except FAILURES as exc:
            why.append(str(exc))
    if not trials or not any(f["score"] > 0.62 and f["width"] <= 0.105 for f in trials):
        # A broad proposal should not force the entire rectangle into a single grasp.
        # Infer the radial near surface, then check actual silhouette edges in this frame.
        pts = view.xyz[view.mask(b)]
        pts = pts[(pts[:, 2] > level + 0.025) & (pts[:, 2] < level + 0.335)]
        if len(pts) >= 48:
            med = np.median(pts, 0)
            near = pts[np.linalg.norm(pts[:, :2] - med[:2], axis=1) < 0.078]
            if len(near) >= 35:
                axis = np.r_[med[:2] - view.o[:2], 0.0]
                axis /= max(0.01, np.linalg.norm(axis))
                lat = np.array([-axis[1], axis[0], 0.0])
                height = float(np.percentile(near[:, 2], 97) - level)
                span = np.diff(np.percentile(near @ lat, [10, 90]))[0]
                if 0.018 < span < 0.139 and 0.052 < height < 0.28:
                    width = float(np.clip(span * 1.16, 0.025, 0.115))
                    center = axis * (np.percentile(near @ axis, 15) + 0.44 * width) + lat * np.median(
                        near @ lat
                    )
                    center[2] = level + 0.5 * height
                    angle = normal(view, expand(b, 125, 68), center, level)
                    prior = {
                        "center": center.tolist(),
                        "angle": float(angle),
                        "width": width,
                        "height": height,
                        "support": level,
                        "box": b.tolist(),
                    }
                    try:
                        fit = contour.object_fit(
                            prior, view.rgb, view.K, view.o, view.axes, radius_xy=0.047
                        )
                        if fit["score"] >= 0.70:
                            trials.append({**prior, **fit})
                    except FAILURES as exc:
                        why.append(str(exc))
    accepted = []
    for f in trials:
        if not (0.023 <= f["width"] <= 0.105 and 0.055 <= f["height"] <= 0.28):
            why.append("unsupported width or height for one hand")
            continue
        if not (f["score"] >= 0.60 and 0.32 < f["support"] < 1.28 and 0.20 < f["center"][0] < 2.3):
            why.append("weak upright fit or inaccessible support")
            continue
        uv = project(np.asarray(f["center"]), view.K, view.o, view.axes)
        if not (np.all(uv >= b[:2] - 2) and np.all(uv <= b[2:] + 2)):
            why.append("fit drifted off the requested item")
            continue
        accepted.append(f)
    if not accepted:
        raise ValueError(why[-1] if why else "object not isolated")
    return max(accepted, key=lambda row: row["score"])


def slider(view, box):
    """Measure the extension relative to the leading edge of the adjacent upper plane."""
    b = pixel_box(box, view.rgb.shape)
    x, y, r, t = b
    if (r - x) < 0.95 * (t - y) or (r - x) < 8:
        raise ValueError("no horizontal pull grip")
    try:
        f = hardware.drawer(view, [box])
    except FAILURES:
        bar = hardware.bar(view, b, False)
        if not 0.04 < bar["width"] < 0.38:
            raise ValueError("ambiguous grip span")
        f = dict(bar, action="pull", tool="both", goal=None, feature_points=int(view.mask(b).sum()))
    c = np.array(f["center"])
    up = view.xyz[view.mask(expand(b, 86, 134))]
    up = up[
        (up[:, 2] > c[2] + 0.045)
        & (up[:, 2] < c[2] + 0.235)
        & (np.linalg.norm(up[:, :2] - c[:2], axis=1) < 0.68)
    ]
    if len(up) < 120:
        raise ValueError("no support behind the grip")
    z = mode(up[:, 2])
    plane = up[abs(up[:, 2] - z) < 0.018]
    if len(plane) < 96:
        raise ValueError("insufficient level surface")
    a = normal(view, expand(b, 85, 125), c, z)
    u, v = hardware.frame(a)
    plane = plane[np.abs((plane - c) @ v) < max(0.105, 0.47 * f["width"])]
    if len(plane) < 85:
        raise ValueError("opening outside measured surface")
    front = (plane - c) @ u
    if np.ptp(front) < 0.08 or abs(a) > 1.02:
        raise ValueError("surface orientation uncertain")
    # A protruding grip alone leaves the face nearly flush. A real gap must exceed its projection.
    gap = float(np.percentile(front, 6) - f.get("projection", 0.027))
    if not -0.04 < gap < 0.54:
        raise ValueError("unreliable face to edge displacement")
    mark = project(c, view.K, view.o, view.axes)
    if not (np.all(mark >= b[:2] - 8) and np.all(mark <= b[2:] + 8)):
        raise ValueError("grip projection misses location")
    f.update(angle=float(a), height=float(z - c[2]), support=float(z))
    return f, gap


def adjusted_slider_boxes(view, box):
    """Probe the central contact part of a large, possibly loose, localization."""
    b = pixel_box(box, view.rgb.shape)
    x, y, r, t = b
    yield box
    for margin in (0.12, 0.22):
        inner = expand(b, -(r - x) * margin, -(t - y) * 0.08)
        yield normalize(inner, view.rgb.shape)


def aperture(f, gap, item):
    """Estimate drop centre only when the opening can contain the fitted item."""
    if gap < max(0.078, item["width"] + 0.028):
        raise ValueError("not enough measured opening for this object")
    if abs(f["support"] - item["support"]) > 0.17:
        raise ValueError("unconfirmed landing level")
    u, _ = hardware.frame(f["angle"])
    goal = np.array(f["center"]) + (0.5 * gap + 0.024) * u
    goal[2] = f["support"] - min(0.056, 0.5 * f["height"])
    return goal


def opening_access(view, regions, plan):
    diagnoses = []
    handles = []
    for hint in regions.get("handle", []):
        box = hint["box"]
        if any(agrees(box, t["box"]) for t in regions.get("target", [])):
            diagnoses.append("handle overlaps the requested item")
            continue
        if (
            plan["mechanism_role"] == "destination"
            and regions.get("receiver")
            and not any(
                dest["box"][0] - 35 < (box[0] + box[2]) / 2 < dest["box"][2] + 35
                for dest in regions["receiver"]
            )
        ):
            diagnoses.append("handle does not line up with requested receiver")
            continue
        if plan["mechanism"] == "slide":
            for b in adjusted_slider_boxes(view, box):
                try:
                    f, gap = slider(view, b)
                    handles.append((hint["source"], f, gap))
                    break
                except FAILURES as exc:
                    diagnoses.append(str(exc))
        elif plan["mechanism"] == "swing":
            try:
                f = hardware.sense(view, "swing", {"box": box}, [])
                handles.append((hint["source"], f, None))
            except FAILURES as exc:
                diagnoses.append(str(exc))
    if not handles:
        raise ValueError(diagnoses[-1] if diagnoses else "handle not located in current image")
    gaps = [gap for _, _, gap in handles if gap is not None]
    if gaps and np.ptp(gaps) > 0.105:
        raise ValueError("conflicting opening measurements")
    return handles[0]
