"""Motion stereo from a single camera. All geometry is expressed in the startup frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)


def pixel_box(box, shape):
    if box is None:
        raise ValueError("a required contact region was not visible")
    h, w = shape[:2]
    return np.asarray(box) * np.array([w, h, w, h]) * 0.001


def project(points, K, origin, axes):
    cam = (points - origin) @ axes
    xy = cam @ K.T
    return xy[..., :2] / xy[..., 2:3].clip(0.0001) - 0.5


def bearing(uv, K, axes):
    return (
        np.column_stack((np.asarray(uv).reshape(-1, 2) + 0.5, np.ones(np.asarray(uv).size // 2)))
        @ np.linalg.inv(K).T
        @ axes.T
    )


def triangulate(images, origins, axes, K):
    """Rectify left and right views to a common basis, check reverse matches."""
    mid, left, right = images
    o, l, r = origins
    a, b, c = axes
    h, w = mid.shape[:2]
    baseline = np.linalg.norm(r - l)
    if baseline < 0.05:
        raise ValueError("not enough motion for triangulation")
    ex = (r - l) / baseline
    ey = np.cross(a[:, 2], ex)
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    aligned = np.stack([ex, ey, ez], 1)
    mult = 2
    f = mult * K[0, 0]
    # Include a horizontal margin for the disparity search near the image edge.
    W, H = w * mult + 400, h * mult + 192
    M = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])

    def rect(rgb, rotation):
        t = cv2.getPerspectiveTransform(
            np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], np.float32),
            project(bearing([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], K, rotation), M, 0.0, aligned).astype(
                np.float32
            ),
        )
        return cv2.warpPerspective(rgb, t, (W, H), flags=cv2.INTER_LINEAR)

    im1, im2 = rect(left, b), rect(right, c)

    def match(x, y):
        algo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=192,
            blockSize=5,
            P1=8 * 3 * 5**2,
            P2=32 * 3 * 5**2,
            disp12MaxDiff=2,
            uniquenessRatio=5,
            speckleWindowSize=70,
            speckleRange=2,
            preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        return algo.compute(x, y).astype(float) / 16

    d1 = match(im1, im2)
    d2 = match(im2[:, ::-1], im1[:, ::-1])[:, ::-1]
    y, x = np.nonzero((d1 > f * baseline / 5) & (d1 < f * baseline / 0.4) & (im1.max(2) > 5))
    disparity = d1[y, x]
    err = np.abs(disparity - d2[y, np.rint(x - disparity).astype(int)])
    ok = err < 1.7
    x, y, disparity = x[ok], y[ok], disparity[ok]
    pts = l + bearing(np.c_[x, y], M, aligned) * (f * baseline / disparity)[:, None]
    uv = project(pts, K, o, a)
    u, v = np.rint(uv).astype(int).T
    good = (
        (u >= 0) & (v >= 0) & (v < h) & (u < w) & (pts[:, 2] > -0.15) & (pts[:, 2] < 2.0) & (pts[:, 0] > 0.1)
    )
    u, v = u[good], v[good]
    pts = pts[good]
    colors = im1[y[good], x[good]]
    matcherr = np.abs(mid[v, u].astype(float) - colors).mean(1)
    valid = matcherr < 42
    return pts[valid], uv[good][valid]


class View:
    def __init__(self, src):
        rec = json.loads((src / "observation.json").read_text())
        if set(rec) != {"intrinsic", "instruction", "frames"}:
            raise ValueError("unexpected sensor data")
        self.K = np.array(rec["intrinsic"])
        frames = rec["frames"]
        if len(frames) != 3 or any(set(f) != {"image", "origin", "axes", "t"} for f in frames):
            raise ValueError("invalid RGB packet")
        if any(f["image"] != f"rgb_{round(f['t'] * 50):04d}.png" for f in frames):
            raise ValueError("image must be an onboard observation")
        photos = [np.asarray(Image.open(src / f["image"]).convert("RGB")) for f in frames]
        pos = np.array([f["origin"] for f in frames])
        axes = np.array([f["axes"] for f in frames])
        self.rgb = photos[0]
        self.o, self.axes = pos[0], axes[0]
        self.xyz, self.uv = triangulate(photos, pos, axes, self.K)
        self.u, self.v = self.uv.T

    def mask(self, bounds):
        x, y, s, t = bounds
        return (self.u >= x) & (self.u <= s) & (self.v >= y) & (self.v <= t)

    def ray(self, uv):
        return bearing(uv, self.K, self.axes)[0]

    def intersect(self, uv, axis, level):
        vec = self.ray(uv)
        if abs(axis @ vec) < 1e-4:
            raise ValueError("ray is parallel to plane")
        d = (level - axis @ self.o) / (axis @ vec)
        if not 0.15 < d < 6:
            raise ValueError("out-of-range ray")
        return self.o + vec * d

    def ground(self, uv, height=0.0):
        return self.intersect(uv, np.array([0.0, 0.0, 1.0]), height)

    def quantiles(self, bounds):
        return np.percentile(self.xyz[self.mask(bounds)], [5, 25, 50, 75, 95], axis=0)


def mode(values, step=0.008):
    if len(values) < 16:
        raise ValueError("insufficient stereo support")
    centers = np.arange(values.min() - step, values.max() + 2 * step, step)
    n, _ = np.histogram(values, centers)
    i = np.argmax(np.convolve(n, [0.5, 1, 0.5], mode="same")[: len(n)])
    return float(np.median(values[np.abs(values - centers[i] - step / 2) < step * 1.8]))


def expand(box, x, y):
    return box + np.array([-x, -y, x, y])


def normal(view, b, center, height):
    """Estimate a horizontal surface normal from long transverse line segments."""
    x, y, s, t = b
    edges = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(
        cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY)
    )[0]
    if edges is None:
        return float(np.arctan2(center[1], center[0]))
    lines = edges.reshape(-1, 4)
    lengths = np.linalg.norm(lines[:, 2:] - lines[:, :2], axis=1)
    mid = 0.5 * (lines[:, :2] + lines[:, 2:])
    relevant = (mid[:, 0] >= x) & (mid[:, 0] <= s) & (mid[:, 1] >= y) & (mid[:, 1] <= t)
    relevant &= (lengths > max(18, (s - x) * 0.18)) & (abs(lines[:, 0] - lines[:, 2]) > lengths * 0.65)
    angles = []
    weights = []
    for i in np.flatnonzero(relevant):
        line = lines[i].reshape(2, 2)
        try:
            vec = view.ground(line[0], height) - view.ground(line[1], height)
        except ValueError:
            continue
        axis = np.array([vec[1], -vec[0]])
        if axis @ center[:2] < 0:
            axis = -axis
        a = np.arctan2(axis[1], axis[0])
        if abs(a) > 1.5:
            continue
        angles.append(a)
        weights.append(lengths[i] ** 2)
    if not weights:
        return float(np.arctan2(center[1], center[0]))
    order = np.argsort(angles)
    return float(
        np.array(angles)[order][np.searchsorted(np.cumsum(np.array(weights)[order]), sum(weights) * 0.5)]
    )


def segment(view, b, kind):
    """Measure an interaction region from stereo. No text, IDs or absolute pose priors."""
    xyz = view.xyz
    x, y, s, t = b
    middle = (b[:2] + b[2:]) / 2
    region = view.mask(b)
    cloud = xyz[region]
    if len(cloud) < 25:
        raise ValueError("no reliable stereo correspondences")
    if kind == "kick":
        from scipy.optimize import least_squares

        # Fit a sphere tangent to the ground against the front visible skin.
        data = cloud[(cloud[:, 2] > 0.02) & (cloud[:, 2] < 0.5)][::4]
        if len(data) < 12:
            raise ValueError("sphere not visible")
        initial = np.median(data, axis=0)

        def res(c):
            return np.linalg.norm(c - data, axis=1) - c[2]

        center = least_squares(res, initial, loss="soft_l1", f_scale=0.009).x
        if not 0.015 < center[2] < 0.35:
            raise ValueError("no compact ground object")
        return center, 2 * center[2], 2 * center[2], 0.0, 0.0
    if kind == "push":
        # The closest elevated horizontal structure supplies a push surface.
        pts = cloud[
            (cloud[:, 2] > 0.65) & (cloud[:, 2] < 1.2) & (np.linalg.norm(cloud[:, :2], axis=1) < 1.15)
        ]
        z = mode(pts[:, 2])
        rail = pts[abs(pts[:, 2] - z) < 0.032]
        mid = np.median(rail, axis=0)
        pixels = project(rail, view.K, view.o, view.axes)
        roi = np.array(
            [x, max(y, np.percentile(pixels[:, 1], 2) - 16), s, min(t, np.percentile(pixels[:, 1], 98) + 30)]
        )
        angle = normal(view, roi, mid, z)
        f = np.array([np.cos(angle), np.sin(angle), 0.0])
        # Recover centre of the accessible section even if one side is truncated.
        lat = np.array([-f[1], f[0], 0.0])
        base = cloud[
            (cloud[:, 2] > 0.18)
            & (cloud[:, 2] < z - 0.15)
            & (cloud @ f > mid @ f)
            & (cloud @ f < mid @ f + 0.7)
        ]
        side = np.median(base @ lat) if len(base) > 80 else 0.0
        side = float(np.clip(side, -0.1, 0.1))
        return f * np.median(rail @ f) + lat * side + [0, 0, z], 0.5, 0.06, angle, 0.0
    margin = max(40, (s - x) * 0.7)
    context = view.mask(expand(b, margin, margin))
    pts = xyz[context]
    near = pts[(pts[:, 2] > 0.22) & (pts[:, 2] < 1.15)]
    base = mode(near[:, 2])
    if kind in ("fold_down", "pull"):
        ctr = np.median(cloud, axis=0)
        angle = normal(view, expand(b, (s - x) * 0.52, 28), ctr, base)
        f = np.array([np.cos(angle), np.sin(angle), 0])
        side = np.array([-f[1], f[0], 0])
        dist = mode(cloud @ f)
        center = view.intersect(middle, f, dist)
        span = np.linalg.norm(
            view.intersect([x, middle[1]], f, dist) - view.intersect([s, middle[1]], f, dist)
        )
        if kind == "fold_down":
            edge = view.intersect([middle[0], y], f, dist)
            height = float(np.clip(edge[2] - base, 0.08, 0.65))
            center[2] = base + 0.5 * height
            return center, span, height, angle, base
        # A pull bar protrudes in front of the panel. Use its visible lower lip.
        out = xyz[view.mask(expand(b, 0, (t - y) * 0.55))]
        lip = out[((out @ f) < dist - 0.014) & ((out @ f) > dist - 0.09)]
        if len(lip) > 15:
            center = np.median(lip, axis=0)
            span = np.percentile(lip @ side, 95) - np.percentile(lip @ side, 5)
        return center, float(np.clip(span, 0.035, 0.34)), float(max(0.01, base - center[2])), angle, base

    # A small object standing above a horizontal support. Use the width of
    # the visible surface to estimate the hidden centre of the grasp envelope.
    obj = cloud[(cloud[:, 2] > base + 0.023) & (cloud[:, 2] < base + 0.45)]
    if len(obj) < 24:
        raise ValueError("no visible object above support")
    p = np.median(obj, axis=0)
    obj = obj[np.linalg.norm(obj[:, :2] - p[:2], axis=1) < 0.11]
    if len(obj) < 18:
        raise ValueError("disconnected surface")
    top = np.percentile(obj[:, 2], 96)
    h = top - base
    axis = np.r_[p[:2] - view.o[:2], 0.0]
    axis /= np.linalg.norm(axis)
    lat = np.array([-axis[1], axis[0], 0.0])
    width = float(np.clip(np.percentile(obj @ lat, 97) - np.percentile(obj @ lat, 3), 0.02, 0.13))
    center = (
        axis * (np.percentile(obj @ axis, 15) + width * 0.44)
        + lat * np.median(obj @ lat)
        + [0, 0, base + h * 0.5]
    )
    angle = normal(view, expand(b, margin * 1.5, margin * 1.5), center, base)
    return center, width, h, angle, base


def describe(view, program):
    items = []
    for move in program["moves"]:
        b = pixel_box(move["box"], view.rgb.shape)
        kind = move["action"]
        center, width, height, yaw, ground = segment(view, b, kind)
        goal = None
        if move["goal"] is not None:
            bound = pixel_box(move["goal"], view.rgb.shape)
            xx, yy, ss, tt = bound
            if kind == "kick":
                goal = view.ground([(xx + ss) * 0.5, tt])
                yaw = np.arctan2(goal[1], goal[0])
            elif kind in ("carry", "sweep"):
                # A region overlapping the handle of a closed receptacle is
                # not a visible landing plane. The pull will expose the plane.
                if items and items[-1]["action"] == "pull":
                    prev = np.array(items[-1]["box"])
                    intersection = np.maximum(
                        0, np.minimum(prev[2:], bound[2:]) - np.maximum(prev[:2], bound[:2])
                    ).prod()
                    if intersection > 0.25 * np.minimum(
                        (prev[2:] - prev[:2]).prod(), (bound[2:] - bound[:2]).prod()
                    ):
                        bound = np.zeros(4)
                pts = view.xyz[view.mask(bound)]
                pts = pts[(pts[:, 2] > ground - 0.025) & (pts[:, 2] < ground + 0.32)]
                if len(pts) > 50:
                    upper = np.percentile(pts[:, 2], 95)
                    goal = view.ground([(xx + ss) * 0.5, yy + 0.37 * (tt - yy)], upper)
            elif kind == "push":
                axis = np.r_[np.cos(yaw), np.sin(yaw), 0.0]
                side = np.r_[-axis[1], axis[0], 0.0]
                pts = view.xyz[view.mask(bound)]
                front = pts @ axis
                ahead = (front > center @ axis + 0.2) & (np.abs(pts @ side) < 0.45) & (pts[:, 2] > 0.15)
                if ahead.sum() > 50:
                    far = np.percentile(front[ahead], 98)
                    goal = center + axis * np.clip(far - center @ axis - 0.35, 0.5, 1.7)
        if kind == "kick" and goal is None:
            raise ValueError("no visible target")
        if kind in ("carry", "sweep") and goal is None and not items:
            raise ValueError("unseen destination")
        items.append(
            dict(
                action=kind,
                tool=move["tool"],
                center=center.tolist(),
                angle=float(yaw),
                width=float(width),
                height=float(height),
                support=ground,
                box=b.tolist(),
                goal=None if goal is None else goal.tolist(),
                feature_points=int(view.mask(b).sum()),
            )
        )
    return items


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--plans", type=Path, required=True)
    args = a.parse_args()
    for p in sorted(args.plans.glob("*/intent.json")):
        src = args.input / p.parent.name
        if (src / "rgb_0000.png").read_bytes() != (p.parent / "image.png").read_bytes():
            raise ValueError("stale image")
        try:
            rows = describe(View(src), json.loads(p.read_text()))
        except ValueError as exc:
            (p.parent / "error.json").write_text(json.dumps(dict(error=str(exc))))
            print(p.parent.name, exc, flush=True)
            continue
        (p.parent / "features.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        print(p.parent.name, rows, flush=True)


if __name__ == "__main__":
    main()
