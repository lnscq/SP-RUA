"""Cross-check a pull with fresh image edges near the expected upper lip."""

import cv2
import numpy as np

from s2b.experience.hardware import frame
from s2b.onboard.vision import bearing


def gap_evidence(rgb, K, origin, axes, grip):
    """Approximate the opening from the spacing of long edges on an upper reference plane.

    Require a transverse pair spanning the centre and extending past the bar. Reject
    isolated bars and lines on the background. This is a cue, never a success test.
    """
    u, v = frame(grip["angle"])
    c = np.array(grip["center"], float)
    c[2] = grip["support"]
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    )[0]
    if segments is None or origin[2] < c[2] + 0.125:
        return {}
    ab = segments.reshape(-1, 2, 2)
    rays = bearing(ab.reshape(-1, 2), K, axes).reshape(-1, 2, 3)
    downward = (rays[:, :, 2] < -0.13).all(axis=1)
    pts = origin + rays[downward] * ((c[2] - origin[2]) / rays[downward, :, 2:3])
    span = (pts - c) @ v
    pos = (pts - c) @ u
    width = grip["width"]
    candidates = []
    for line, across, along in zip(ab[downward], span, pos, strict=True):
        w = float(np.ptp(across))
        if not (
            0.95 * width < w < 0.85
            and np.ptp(along) < min(0.042, 0.17 * w)
            and across.min() < 0.60 * width
            and across.max() > -0.60 * width
            and -0.34 < along.mean() < 0.13
        ):
            continue
        # Exclude low contrast perspective grid lines in empty background.
        x, y = np.rint(line.mean(0)).astype(int)
        if not (3 < y < len(rgb) - 4 and 1 < x < rgb.shape[1] - 1):
            continue
        contrast = float(np.mean(abs(rgb[y - 3, x].astype(float) - rgb[y + 3, x])))
        if contrast < 21:
            continue
        candidates.append((float(along.mean()), w, round(contrast)))
    near = [a for a, w, t in candidates if -0.06 < a < 0.13]
    if not near:
        return {}
    back = max(near)
    lips = [a for a, w, t in candidates if 0.04 < back - a < 0.32]
    estimate = round((back - min(lips)) * 1e3) if lips else None
    return {
        "separate_transverse_edges": bool(lips),
        "rim_spacing_mm": estimate,
        "supporting_lines": len(candidates),
    }
