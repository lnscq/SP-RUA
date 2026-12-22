"""Metric refinement of an upright grasp envelope using the edges of a single calibrated RGB image."""

import cv2
import numpy as np

from s2b.onboard.vision import project

cv2.setNumThreads(1)


def outline(params, base, origin):
    """Approximate the two apparent verticals, top and visible lower lip of an upright silhouette."""
    xy = params[:, :2]
    radius = params[:, 2:3]
    height = params[:, 3:4]
    away = xy - origin[:2]
    norm = np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1.0e-4)
    axis = away / norm
    beta = np.clip(radius / norm, 0, 0.95)
    side = np.column_stack([-axis[:, 1], axis[:, 0]])
    tall = np.linspace(0.08, 0.91, 12)
    x = -beta * radius
    y = radius * np.sqrt(1 - beta**2)
    mid = xy + x * axis
    rails = np.stack([mid + y * side, mid - y * side], 1)
    points = np.empty((len(xy), 56, 3))
    points[:, :24, :2] = np.repeat(rails, 12, axis=1)
    points[:, :24, 2] = base + height * np.tile(tall, 2)[None, :]
    angles = np.r_[np.linspace(-np.pi, np.pi, 20, endpoint=False), np.linspace(-1.28, 1.28, 12)]
    pts = -np.cos(angles)[None, :, None] * axis[:, None, :] + np.sin(angles)[None, :, None] * side[:, None, :]
    points[:, 24:, :2] = xy[:, None, :] + radius[:, None, :] * pts
    points[:, 24:44, 2] = base + height
    points[:, 44:, 2] = base
    return points


def edges(rgb):
    blurred = cv2.GaussianBlur(rgb, (3, 3), 0.65)
    e = cv2.Canny(blurred, 24, 53, L2gradient=True)
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def refine(rgb, K, origin, axes, prior, base, radius_xy=0.054):
    """Coarse to fine robust Chamfer fit in metres. A clipped observation may be rejected."""
    initial = np.array(prior, dtype=float)
    if (
        initial.shape != (4,)
        or not np.isfinite(initial).all()
        or not (
            0.011 <= initial[2] <= 0.076
            and 0.043 <= initial[3] <= 0.44
            and np.linalg.norm(initial[:2] - origin[:2]) > 0.08
        )
    ):
        raise ValueError("inapplicable upright contact")
    dist = edges(rgb)
    pixel = project(np.r_[initial[:2], base + 0.5 * initial[3]], K, origin, axes)
    if not ((pixel >= -70).all() and (pixel < np.asarray(rgb.shape[1::-1]) + 70).all()):
        raise ValueError("grasp area outside camera")

    def score(params, sigma):
        uv = project(outline(params, base, origin), K, origin, axes)
        sampled = cv2.remap(
            dist,
            uv.astype(np.float32),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=100.0,
        )
        values = np.exp(-(sampled**2) / sigma**2)
        quality = (
            0.28 * values[:, :12].mean(1)
            + 0.28 * values[:, 12:24].mean(1)
            + 0.26 * values[:, 24:44].mean(1)
            + 0.18 * values[:, 44:].mean(1)
        )
        reg = 0.025 * np.sum(((params - initial) / [radius_xy, radius_xy, 0.007, 0.016]) ** 2, 1)
        return quality - reg

    centers = initial[None, :]
    for scale, sigma in [(1, 3.8), (0.34, 2.2), (0.12, 1.65), (0.04, 1.25)]:
        m = 7 if scale == 1 else 3
        x = np.linspace(-radius_xy, radius_xy, 2 * m + 1) * scale
        shape = np.arange(-1, 2) * scale
        grid = np.stack(np.meshgrid(x, x, 0.005 * shape, 0.014 * shape), -1).reshape(-1, 4)
        candidates = (centers[:, None, :] + grid[None, :, :]).reshape(-1, 4)
        values = score(candidates, sigma)
        ranking = np.argsort(-values, kind="stable")
        best = ranking[0]
        centers = candidates[ranking[:6]]
        if scale == 0.04:
            return candidates[best], float(values[best])
    raise AssertionError


def object_fit(f, rgb, K, origin, axes, radius_xy=0.054):
    baseline = [*f["center"][:2], f["width"] / 2, f["height"]]
    params, quality = refine(rgb, K, origin, axes, baseline, f["support"], radius_xy)
    return dict(
        center=[*params[:2].tolist(), float(f["support"] + 0.5 * params[3])],
        width=float(2 * params[2]),
        height=float(params[3]),
        score=quality,
    )
