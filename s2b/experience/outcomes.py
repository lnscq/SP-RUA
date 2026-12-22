"""Practice objective for mechanical interactions using visual changes and robot encoders only."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from s2b.agent import save
from s2b.onboard.evidence import Evidence
from s2b.onboard.reflect import read
from s2b.onboard.vision import bearing, project

from .hardware import frame
from .manipulate import ROOT
from .practice import load_signal, parallel

cv2.setNumThreads(1)


def clip(x):
    return float(np.clip(x, 0.0, 1.0))


class Shots:
    def __init__(self, dst):
        self.folder = dst
        self.meta = read(dst / "experience.json")
        self.f = self.meta["features"]
        self.c = np.asarray(self.f["center"])
        self.u, self.v = frame(self.f["angle"])
        self.K = np.asarray(read(dst / "calibration.json")["K"])
        self.frames = {r["k"]: r for r in read(dst / "views.json")}
        self.clock = read(dst / "clock.json")

    def view(self, key):
        k = round(self.clock[key][-1] * 50) if isinstance(key, str) else key
        r = self.frames[k]
        img = cv2.imread(str(self.folder / r["image"]))
        return img, np.array(r["origin"]), np.array(r["axes"])

    def draw(self):
        f = self.f
        c = self.c.copy()
        c[2] = f["support"]
        # The forward edge of the opened cavity must stay exposed after the hook is withdrawn.
        reach = []
        for tick in ("draw", "unhook", "clear_grip", "observe"):
            x = Evidence.rail(self, tick, c, self.u, self.v, max(0.104, f["width"]), -0.44, 0.10)
            reach.append(0.0 if x is None else max(0.0, -x))
        moved = float(0.7 * max(reach[-2:]) + 0.3 * np.median(reach))
        return clip((moved - 0.065) / 0.12), dict(rail_m=reach, travel=moved)

    def press(self):
        # Before pushing, orient a patch at the door. A walk opens a path if the pelvis
        # can advance past that plane and most of the panel's original texture departs.
        data = load_signal(self.folder)
        poses = data["poses"]
        along = (poses[:, 0, :3] - self.c) @ self.u
        image, _, _ = self.view("observe")
        start, _, _ = self.view("approach")

        def portion(bgr):
            roi = bgr[:230, 168:504]
            return float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1] > 60))

        changed = clip((portion(start) - portion(image)) / 0.44)
        through = clip((np.median(along[-20:]) + 0.23) / 0.49)
        balance = clip((np.percentile(poses[:, 0, 2], 1) - 0.42) / 0.15)
        return balance * (0.72 * through + 0.28 * changed), dict(
            through=float(along[-1]), progress=through, change=changed
        )

    def strike(self):
        from .shifts import folder

        source = folder(self.meta["episode"], self.meta.get("variation", 0))
        rgb = cv2.imread(str(source / "input/rgb_0000.png"))
        x, y, r, t = np.rint(self.f["box"]).astype(int)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)[y:t, x:r].astype(float)
        pixels = hsv[hsv[:, :, 1] > 55]
        if len(pixels) < 6:
            return 0.0, dict(seen=0)
        hue, sat, val = np.median(pixels, 0)
        pos = []
        for k in sorted(self.frames):
            bgr, o, a = self.view(k)
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
            mask = (
                (abs((hsv[:, :, 0] - hue + 90) % 180 - 90) < 11)
                & (hsv[:, :, 1] > sat * 0.60)
                & (hsv[:, :, 2] > val * 0.48)
            )
            n, _, stats, uv = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            if n < 2:
                continue
            j = 1 + np.argmax(stats[1:, 4])
            if stats[j, 4] < 8:
                continue
            ray = bearing(uv[j], self.K, a)[0]
            if ray[2] >= -0.16:
                continue
            loc = o + ray * ((self.f["width"] - o[2]) / ray[2])
            if np.linalg.norm(loc - self.c) > 2.2:
                continue
            pos.append((float((loc - self.c) @ self.u), float((loc - self.c) @ self.v)))
        if len(pos) < 2:
            return 0.0, dict(seen=len(pos))
        p = np.array(pos)
        moved = float(np.percentile(p[-5:, 0], 65))
        drift = float(np.median(np.abs(p[-5:, 1])))
        return clip((moved - 0.03) / 0.46) * (0.77 + 0.23 * clip(1.0 - drift / 0.38)), dict(
            seen=len(pos), forward=moved, drift=drift
        )

    def extent(self, tick):
        """Find a long top edge turning out from the panel in the handle's horizontal plane."""
        bgr, o, a = self.view(tick)
        plane = self.c.copy()
        plane[2] += self.f["height"] * 0.55
        seg = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))[
            0
        ]
        if seg is None:
            return 0.0
        rays = bearing(seg.reshape(-1, 2), self.K, a).reshape(-1, 2, 3)
        points = o + rays * (plane[2] - o[2]) / np.minimum(-0.001, rays[:, :, 2:]) - plane
        xy = points @ np.stack([self.u, self.v], 1)
        length = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1)
        near = np.max(xy[:, :, 0], axis=1)
        far = np.min(xy[:, :, 0], axis=1)
        width = np.max(np.abs(xy[:, :, 1]), axis=1)
        good = (
            (near < 0.08)
            & (near > -0.17)
            & (far < -0.12)
            & (far > -0.67)
            & (length > 0.10)
            & (length < 0.64)
            & (width < 0.69)
        )
        if not good.any():
            return 0.0
        return float((near - far)[good].max())

    def agreement(self, tick):
        """Photometric match of the closed panel after removing robot motion by FK."""

        def rectify(p, x, y):
            image, o, a = self.view(p)
            pts = self.c + self.f["projection"] * self.u + x[..., None] * self.v
            pts[:, :, 2] += y
            uv = project(pts, self.K, o, a).astype(np.float32)
            pix = cv2.remap(image, uv, None, cv2.INTER_LINEAR)
            return cv2.cvtColor(pix, cv2.COLOR_BGR2GRAY)

        a = np.linspace(-0.09, 0.09, 74)
        b = np.linspace(-0.108, 0.108, 89)
        template = rectify("approach", *np.meshgrid(a, b))
        after = rectify(tick, *np.meshgrid(np.linspace(-0.14, 0.14, 115), np.linspace(-0.148, 0.148, 122)))
        best = cv2.matchTemplate(after, template, cv2.TM_CCOEFF_NORMED).max()
        return float(best)

    def swing(self):
        opening = [self.extent(k) for k in ("rotate", "swing", "disengage", "open")]
        final = self.agreement("observe")
        moved = clip((max(opening) - 0.12) / 0.19)
        closed = clip((final - 0.58) / 0.25)
        return moved * (0.36 + 0.64 * closed), dict(open=opening, final=final, moved=moved, closed=closed)

    def assess(self):
        rule = self.meta["operation"]
        score, stats = getattr(self, rule)()
        ok = float(self.meta["min_z"] > 0.38)
        return dict(
            episode=self.meta["episode"],
            candidate=self.meta["candidate"],
            skill=rule,
            parameters=self.meta["params"],
            value=float(score * ok),
            evidence=stats,
        )


def assess(src):
    return Shots(src).assess()


def aggregate(rows):
    results = {}
    for op in sorted({r["skill"] for r in rows}):
        scores = []
        group = [r for r in rows if r["skill"] == op]
        for j in sorted({r["candidate"] for r in group}):
            subset = [r for r in group if r["candidate"] == j]
            x = np.array([r["value"] for r in subset])
            val = 0.82 * x.mean() + 0.18 * np.percentile(x, 15)
            assert all(r["parameters"] == subset[0]["parameters"] for r in subset)
            scores.append(
                dict(
                    candidate=j,
                    average=float(x.mean()),
                    quality=float(val),
                    values=x.tolist(),
                    parameters=subset[0]["parameters"],
                )
            )
        results[op] = sorted(scores, key=lambda r: -r["quality"])
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=10)
    opt = p.parse_args()
    dirs = [f.parent for f in sorted(opt.root.glob("*/*/*/experience.json"))]
    rows = parallel(assess, [(d,) for d in dirs], opt.workers)
    scores = aggregate(rows)
    for name, table in scores.items():
        print(
            name,
            len(table),
            [(r["candidate"], round(r["quality"], 3), np.round(r["values"], 2).tolist()) for r in table[:4]],
        )
    save(opt.root / "summary.json", dict(choices=scores, trials=rows))
