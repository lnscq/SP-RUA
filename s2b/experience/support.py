"""Look for the transported surface at the hands, not just the requested forces or positions."""

import cv2
import numpy as np

from s2b.onboard.vision import project

from .enclose import hands
from .hardware import frame


def grid(shape, center, angle, n=23):
    u, v = frame(angle)
    axis = np.linspace(-0.47, 0.47, n)
    x, y = np.meshgrid(axis * shape[0], axis * shape[1])
    return center + x[..., None] * u + y[..., None] * v


def patches(rgb, K, o, a, p):
    uv = project(p, K, o, a)
    shape = uv.shape[:-1]
    coords = uv.reshape(-1, shape[-1], 2).astype(np.float32)
    vals = cv2.remap(
        rgb, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    return vals.reshape((*shape, 3)), ((uv >= 2) & (uv < np.asarray(rgb.shape[1::-1]) - 2)).all(-1)


def normalize(image):
    # Separate chromatic agreement from exposure. Complete shadow and blank background are ambiguous.
    s = image.astype(np.float32) / 255.0
    y = s.mean(-1, keepdims=True)
    return np.concatenate([1.85 * (s - y) / (0.27 + y), y], -1)


def gradient(x):
    y = x[..., -1]
    return np.sqrt(np.gradient(y, axis=-2) ** 2 + np.gradient(y, axis=-1) ** 2)


class Surface:
    """Store a rectified view of a grasp candidate. Compare it under small shifts in the moving hand frame."""

    def __init__(self, f, rgb, K, o, a):
        self.f = f
        self.K = K
        self.c = np.array(f["center"])
        self.angle = f["angle"]
        self.shape = [f["depth"], f["width"]]
        self.plane = grid(self.shape, self.c, self.angle)
        self.source, self.visible = patches(rgb, K, o, a, self.plane)
        self.reference = normalize(self.source)
        self.grad = gradient(self.reference)
        self.colors = np.quantile(self.reference[:, :, :3], 0.50, axis=(0, 1))
        self.chroma = float(np.linalg.norm(self.colors))
        self.support = False
        self.initial = None

    def predict(self, poses, hook):
        pair = hands(poses, hook)
        x = pair.mean(0)
        d = pair[0] - pair[1]
        theta = np.arctan2(-d[0], d[1])
        if self.initial is None:
            self.initial = (x.copy(), theta)
        orig, old = self.initial
        a = self.angle + theta - old
        u, v = frame(self.angle)
        u1, v1 = frame(a)
        shift = self.c - orig
        guess = x + u1 * (shift @ u) + v1 * (shift @ v) + [0.0, 0.0, shift[2]]
        return guess, a

    def measure(self, rgb, o, a, center, angle, span=0.055):
        if self.visible.mean() < 0.20:
            return None
        u, v = frame(angle)
        shifts = np.stack(np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-0.8, 0.0, 0.8]), axis=-1).reshape(
            -1, 3
        )
        offset = (u * shifts[:, 0:1] + v * shifts[:, 1:2] + np.r_[0.0, 0.0, 1.0] * shifts[:, 2:3]) * span
        points = grid(self.shape, center, angle)[None] + offset[:, None, None, :]
        vals, valid = patches(rgb, self.K, o, a, points)
        valid &= self.visible
        count = valid.sum((1, 2))
        cover = count / self.visible.sum()
        if cover.max() < 0.18:
            return None
        feature = normalize(vals)
        diff = feature - self.reference
        # Allow a uniform exposure change but retain the structure of shadows and the rim.
        brightness = diff[:, :, :, -1]
        dc = (brightness * valid).sum((1, 2)) / np.maximum(1, count)
        brightness -= np.clip(dc, -0.094, 0.094)[:, None, None]
        error = np.sum((diff / [0.18, 0.18, 0.18, 0.17]) ** 2, -1)
        similarity = (np.exp(-0.5 * error) * valid).sum((1, 2)) / np.maximum(1, count)
        seen = (self.grad > 0.065) & valid
        response = gradient(feature) > 0.047
        edges = (seen & response).sum((1, 2)) / np.maximum(1, seen.sum((1, 2)))
        confidence = np.minimum(1.0, seen.sum((1, 2)) / 20)
        score = (similarity * (1.0 - 0.29 * confidence) + 0.29 * confidence * edges) * np.clip(
            cover / 0.55, 0, 1
        )
        score -= 0.023 * np.linalg.norm(shifts, axis=1)
        j = int(np.argmax(score))
        return dict(
            agreement=float(max(0.0, score[j])),
            similarity=float(similarity[j]),
            edges=float(edges[j]),
            coverage=float(cover[j]),
            expected=np.asarray(center).tolist(),
            correction=offset[j].tolist(),
            angle=float(angle),
        )

    def in_hand(self, rgb, o, a, poses, hook=False):
        pos, angle = self.predict(poses, hook)
        return self.measure(rgb, o, a, pos, angle)


def evidence(values):
    return [0.0 if v is None else v["agreement"] for v in values]
