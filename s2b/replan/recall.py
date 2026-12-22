"""Short-lived visual associations. No metric target survives a change of view."""

import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from s2b.onboard.reflect import read
from s2b.onboard.vision import pixel_box


def valid(box):
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(type(x) in (int, float) and np.isfinite(x) and 0 <= x <= 1000 for x in box)
        and box[2] > box[0]
        and box[3] > box[1]
    )


def extent(xy, shape):
    """Convert a normalized proposal to visible pixel edges."""
    if not valid(xy):
        raise ValueError("invalid image region")
    b = np.rint(pixel_box(xy, shape)).astype(int)
    if (b[2:] - b[:2]).min() < 3:
        raise ValueError("not enough pixels")
    return b


def normalize(b, shape):
    x = np.array(b, dtype=float)
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError("invalid image projection")
    a = np.clip(np.rint(1000 * x / np.tile(shape[1::-1], 2)), 0, 1000).astype(int).tolist()
    if not valid(a):
        raise ValueError("empty projection")
    return a


def intersection(a, b):
    return np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()


def agrees(a, b):
    """Repeated detections must share an area and have comparable scale."""
    if not valid(a) or not valid(b):
        return False
    x, y = np.array(a), np.array(b)
    sizes = [(c[2:] - c[:2]).prod() for c in (x, y)]
    return bool(min(sizes) >= 0.18 * max(sizes) and intersection(x, y) >= 0.45 * min(sizes))


def tokens(name):
    return set(re.findall(r"[a-z0-9]+", (name or "").casefold())) - {
        "a",
        "an",
        "the",
        "on",
        "in",
        "under",
        "above",
        "of",
        "s",
        "by",
        "to",
        "from",
        "white",
        "black",
        "red",
        "green",
        "yellow",
        "small",
        "large",
        "visible",
        "wooden",
        "left",
        "right",
        "top",
        "upper",
        "lower",
        "bottom",
        "open",
        "closed",
    }


def related(a, b):
    if not a or not b:
        return False
    src, dst = (set(re.findall(r"[a-z0-9]+", text.lower())) for text in (a, b))
    for group in (
        {"left", "right"},
        {"upper", "lower"},
        {"top", "bottom"},
        {"white", "black", "red", "green", "blue", "yellow", "pink", "orange"},
    ):
        if group & src and group & dst and not group & src & dst:
            return False
    x, y = tokens(a), tokens(b)
    return bool(x & y) and (x <= y or y <= x or len(x & y) >= 2)


def _match(patch, image, excluded=0.55):
    """Unique multi-scale match and a peak margin outside the winning region."""
    h, w = patch.shape[:2]
    candidates = []
    for scale in (1.0, 0.86, 1.16, 0.72, 1.34):
        sw, sh = round(w * scale), round(h * scale)
        if sw > image.shape[1] or sh > image.shape[0] or min(sw, sh) < 5:
            continue
        patch2 = cv2.resize(patch, (sw, sh))
        if np.max(patch2.std((0, 1))) < 10:
            continue
        corr = cv2.matchTemplate(image, patch2, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(corr)
        candidates.append((best, [x, y, x + sw, y + sh], corr))
    if not candidates:
        raise ValueError("untextured or out of frame")
    score, box, _ = max(candidates, key=lambda m: m[0])
    cx, cy = (np.array(box[:2]) + box[2:]) / 2
    second = -1.0
    for _, other, corr in candidates:
        u, v = (np.array(other[2:]) - other[:2]) / 2
        x, y = np.arange(corr.shape[1]) + u, np.arange(corr.shape[0]) + v
        corr[np.ix_(np.abs(y - cy) < h * excluded, np.abs(x - cx) < w * excluded)] = -1
        second = max(second, cv2.minMaxLoc(corr)[1])
    return np.array(box), score, score - second


@dataclass
class Sighting:
    tick: int
    name: str
    box: list
    rgb: np.ndarray

    def locate(self, current):
        """Discard ambiguous, absent and non-reciprocal matches."""
        if current.shape != self.rgb.shape:
            raise ValueError("camera format changed")
        x, y, r, t = extent(self.box, self.rgb.shape)
        if min(x, y, self.rgb.shape[1] - r, self.rgb.shape[0] - t) < 2:
            raise ValueError("truncated historical patch")
        if min(r - x, t - y) < 6 or (r - x) * (t - y) > 0.23 * current.shape[0] * current.shape[1]:
            raise ValueError("unusable old patch")
        match, score, margin = _match(self.rgb[y:t, x:r], current)
        if score < 0.68 or margin < 0.072:
            raise ValueError("no unique current match")
        i, j, u, v = match
        back, accuracy, _ = _match(current[j:v, i:u], self.rgb)
        err = np.abs(back[:2] + back[2:] - np.array([x + r, y + t])) / 2
        if accuracy < 0.68 or np.any(err > np.maximum(3, 0.23 * np.array([r - x, t - y]))):
            raise ValueError("inconsistent return match")
        return {
            "box": normalize(match, current.shape),
            "similarity": round(score, 4),
            "margin": round(margin, 4),
            "label": self.name,
            "observed": self.tick,
        }


class Recall:
    def __init__(self):
        self.entries = []

    @classmethod
    def opening(cls, packet, plan):
        book = cls()
        rgb = np.array(Image.open(packet / "rgb_0000.png").convert("RGB"))
        path = plan / "baseline/intent.json"
        if path.is_file():
            for move in read(path)["moves"]:
                for label, key in [("part", "box"), ("destination", "goal")]:
                    book.note(0, rgb, move.get(label), move.get(key))
        path = plan / "semantic/semantic.json"
        if path.is_file():
            spec = read(path)
            for label, key in [("target", "box"), ("receiver", "goal")]:
                book.note(0, rgb, spec.get(label), spec.get(key))
        return book

    def note(self, tick, rgb, label, box):
        if (
            not label
            or not valid(box)
            or any(s.tick == tick and s.box == box and s.name == label for s in self.entries)
        ):
            return
        self.entries = self.entries[-23:] + [Sighting(tick, label, box, rgb)]

    def search(self, rgb, name, before):
        results = []
        for s in reversed(self.entries):
            if s.tick >= before or not related(name, s.name):
                continue
            try:
                results.append(s.locate(rgb))
            except (ValueError, cv2.error):
                pass
        results.sort(key=lambda v: (v["similarity"], v["observed"]), reverse=True)
        if len(results) > 1:
            first = np.array(results[0]["box"])
            for other in results[1:]:
                if results[0]["similarity"] - other["similarity"] < 0.05 and not intersection(
                    first, other["box"]
                ):
                    return None
        return results[0] if results else None

    def names(self):
        return list(dict.fromkeys(x.name for x in self.entries))[-10:]


def crop(rgb, hint=None):
    """Resample a target-centric region. Return its transform to the current calibrated frame."""
    h, w = rgb.shape[:2]
    if hint is not None:
        box = extent(hint, rgb.shape)
        size = np.maximum((box[2:] - box[:2]) * 3, [126, 100])
        size = np.minimum(size, [w, h])
        left = np.clip((box[2:] + box[:2] - size) // 2, 0, np.array([w, h]) - size)
        x, y = left
        r, t = left + size
    else:
        x, y, r, t = round(w * 0.16), 0, round(w * 0.84), h
    scale = min(4.0, 740 / max(r - x, t - y))
    detail = cv2.resize(rgb[y:t, x:r], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return detail, [int(a) for a in (x, y, r, t)]


def restore(box, window, shape):
    if not valid(box):
        return None
    x, y, r, t = window
    b = np.array(box) * np.tile([r - x, t - y], 2) / 1000 + np.tile([x, y], 2)
    return normalize(b, shape)
