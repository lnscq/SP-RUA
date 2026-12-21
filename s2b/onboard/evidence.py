"""Deterministic, imperfect evidence from one head camera and local measurements.

These proxies are for ranking practice episodes only. None certifies task success.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from .vision import bearing, project

cv2.setNumThreads(1)


def clip(value):
    return float(np.clip(value, 0.0, 1.0))


def read(path):
    return json.loads(path.read_text())


def axes(f):
    angle = f["angle"]
    return np.r_[np.cos(angle), np.sin(angle), 0.0], np.r_[-np.sin(angle), np.cos(angle), 0.0]


class Evidence:
    def __init__(self, folder, initial):
        self.path = Path(folder)
        self.motion = read(self.path / "motion.json")
        self.features = self.motion["features"]
        self.initial = self.image(initial)
        views = read(self.path / "views.json")
        self.cam = {r["name"]: r for r in views["images"]}
        self.K = np.asarray(views["K"])
        with np.load(self.path / "sensed.npz", allow_pickle=False) as e:
            self.pose, self.palm, self.fingers, self.targets = [
                e[x] for x in ("poses", "palm", "fingers", "targets")
            ]
        self.stats = {}

    def image(self, path):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("missing RGB photo")
        return img

    def view(self, name):
        if not name.replace("_", "").isalnum():
            raise ValueError("invalid camera key")
        rec = self.cam[name]
        return self.image(self.path / (name + ".png")), np.array(rec["origin"]), np.array(rec["axes"])

    def tick(self, phase):
        return self.motion["scan_steps"] + round(self.motion["clock"][phase][1] * 50)

    def signature_color(self, f):
        x, y, s, t = np.rint(f["box"]).astype(int)
        # Core of the grounded patch, to reduce background contamination.
        trim_x, trim_y = (s - x) // 3, (t - y) // 3
        patch = self.initial[y + trim_y : t - trim_y, x + trim_x : s - trim_x]
        if not patch.size:
            raise ValueError("empty image query")
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
        angle = hsv[:, 0] * np.pi / 90
        h = np.angle(np.mean(np.exp(1j * angle) * hsv[:, 1])) * 90 / np.pi % 180
        return h, *np.median(hsv[:, 1:], axis=0)

    def color_filter(self, img, f):
        h, s, v = self.signature_color(f)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(float)
        same = (
            (np.abs((hsv[:, :, 0] - h + 90) % 180 - 90) < 5)
            & (hsv[:, :, 1] >= s * 0.83)
            & (hsv[:, :, 2] >= v * 0.6)
        )
        return cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def folded(self, f):
        # A colored face should disappear without leaving the visual field.
        before, _, _ = self.view("approach")
        after, o, a = self.view("observe")
        center = np.asarray(f["center"])
        uv = project(center, self.K, o, a)
        visible = (uv >= 0).all() and (uv < after.shape[1::-1]).all()
        if not visible:
            return 0.0

        def area(img):
            mask = self.color_filter(img, f)
            return max(
                [
                    cv2.contourArea(c)
                    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                ]
                + [0.0]
            )

        start, final = area(before), area(after)
        self.stats.update(face_before=start, face_after=final)
        return clip(1 - final / max(1, start)) if start >= 120 else 0.0

    def rail(self, name, center, axis, lat, width, near, far):
        """Estimate the nearest transverse edge in a robot-relative height plane."""
        img, o, a = self.view(name)
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        )[0]
        if lines is None:
            return None
        spans = lines.reshape(-1, 2, 2)
        rays = bearing(spans, self.K, a).reshape(-1, 2, 3)
        scale = (center[2] - o[2]) / np.minimum(rays[:, :, 2:], -0.001)
        points = o + rays * scale - center
        x, y = points @ axis, points @ lat
        length = np.abs(y[:, 0] - y[:, 1])
        good = (length > width * 0.73) & (length < width * 4.4) & (np.abs(x[:, 0] - x[:, 1]) < 0.12 * length)
        good &= (x.mean(1) > near) & (x.mean(1) < far) & (np.abs(y.mean(1)) < width * 0.82)
        good &= (scale.min((1, 2)) > 0.1) & (scale.max((1, 2)) < 5.0)
        if not good.any():
            return None
        return float(x[good].mean(1).min())

    def opening(self, f):
        c = np.array(f["center"])
        c[2] = f["support"]
        d, l = axes(f)
        w = f["width"]
        front = self.rail("clear_grip", c, d, l, w, -2.9 * w, w)
        dist = 0.0 if front is None else max(0.0, -front)
        self.stats["pull_edge_m"] = round(dist, 5)
        return clip(dist / max(0.07, w)), dist

    def push(self, f):
        c = np.array(f["center"])
        d, l = axes(f)
        w = f["width"]
        goal = np.array(f["goal"]) if f["goal"] is not None else None
        vals = []
        for name in self.cam:
            if name.startswith("motion_") or name in ("both_palms", "observe", "drive"):
                p = self.rail(name, c, d, l, w, -0.24, 3.5)
                if p is not None:
                    vals.append(p)
        progress = 0.0
        if len(vals) > 3:
            progress = float(np.median(vals[-3:]) - np.median(vals[:2]))
        stride = float(self.pose[-1, 0, :3] @ d - self.pose[self.tick("both_palms"), 0, :3] @ d)
        self.stats.update(rail_progress_m=round(progress, 4), walk_m=round(stride, 4))
        need = (goal - c) @ d if goal is not None else w * 2
        return min(clip(progress / max(need, 0.2)), clip(stride / max(0.2, need * 0.8)))

    def kick(self, f):
        # Radial contrast and radius consistency reject most floor grid cells.
        goal = np.array(f["goal"])[:2]
        center = np.array(f["center"])[:2]
        r = f["width"] * 0.5
        best = []
        for name in self.cam:
            if not name.startswith("motion_"):
                continue
            img, o, a = self.view(name)
            gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
            scale = self.K[0, 0] * r / max(o[2] - r, 0.1)
            circles = cv2.HoughCircles(
                gray,
                cv2.HOUGH_GRADIENT,
                dp=1.15,
                minDist=40,
                param1=140,
                param2=26,
                minRadius=max(7, round(0.45 * scale)),
                maxRadius=round(scale * 1.57),
            )
            if circles is None:
                continue
            xy = circles[0, :, :2]
            rays = bearing(xy, self.K, a)
            dist = (r - o[2]) / np.minimum(-0.001, rays[:, 2])
            expect = self.K[0, 0] * r / dist
            for j in np.where(np.abs(circles[0, :, 2] / expect - 1) < 0.36)[0]:
                x, y, rad = np.rint(circles[0, j]).astype(int)
                sub = gray[max(0, y - rad) : y + rad, max(0, x - rad) : x + rad]
                if sub.size < rad**2 or sub.std() < 59:
                    continue
                obj = (o + dist[j] * rays[j])[:2]
                err = np.linalg.norm(obj - goal)
                if np.linalg.norm(obj - center) < 4 and err < 2.0:
                    best.append((name, float(err)))
        nearby = sorted(dict((k, min(x[1] for x in best if x[0] == k)) for k, _ in best).values())
        self.stats.update(ball_frames=len(nearby), closest_m=[round(x, 4) for x in nearby[:3]])
        if len(nearby) < 2:
            return 0.0
        d = np.mean(nearby[:2])
        return clip(1 - max(d - r, 0.0) / max(0.1, np.linalg.norm(goal - center)))

    def transport(self):
        # A load can change individual finger angles even if the average
        # closure reaches its command. Sustained asymmetry is stronger evidence
        # than the brief arrest of a finger while the hand closes.
        i = self.tick("position")
        hand = int(np.argmax(self.targets[i].reshape(2, 6)[:, 2:].mean(1)))
        a = slice(hand * 6 + 2, hand * 6 + 6)
        delta = self.fingers[:, a] - self.targets[:, a]
        contact = delta.std(1) + 0.12 * np.abs(delta).mean(1)
        holds = []
        for phase in ("lift", "transport", "position"):
            t = self.tick(phase)
            val = float(np.median(contact[t - 10 : t + 1]))
            self.stats[phase + "_deflection_rad"] = round(val, 7)
            holds.append(clip(val / 0.0018))
        c = np.asarray(self.features[-1]["center"])
        z = float(self.palm[self.tick("lift"), hand, 2] - self.palm[self.tick("surround"), hand, 2])
        self.stats["hand_lift_m"] = round(z, 4)
        self.stats["pregrasp_distance_m"] = round(
            float(np.linalg.norm(self.palm[self.tick("surround"), hand] - c)), 5
        )
        lift = clip(z / max(0.06, self.features[-1]["height"] * 0.7))
        grip = lift * (0.2 * holds[0] + 0.2 * min(holds[:2]) + 0.6 * min(holds))
        return grip, hand

    def placement(self, f, dist):
        """Match the visual target to a compact component in a new receptacle."""
        img, o, a = self.view("observe")
        front = self.features[0]
        d, l = axes(front)
        goal = np.array(front["center"]) - d * dist * 0.5
        goal[2] = front["support"] - 0.5 * front["height"]
        w = f["width"]
        mask = self.color_filter(img, f)
        n, labels, stats, uv = cv2.connectedComponentsWithStats(mask, 8)
        candidates = []
        for j in range(1, n):
            width, height, pixels = stats[j, 2:]
            ray = bearing(uv[j], self.K, a)[0]
            if ray[2] >= -0.01:
                continue
            depth = (goal[2] - o[2]) / ray[2]
            expected = w * self.K[0, 0] / depth
            if not (0.12 * expected**2 < pixels < 2.9 * expected**2 and max(width, height) < expected * 2.5):
                continue
            rel = o + depth * ray - goal
            dx, dy = rel @ d, rel @ l
            value = clip(
                1.0
                - max(0, abs(dx) - dist * 0.24) / max(w, dist * 0.7)
                - max(0, abs(dy) - front["width"] * 0.45) / front["width"]
            )
            candidates.append(value)
        return max(candidates, default=0.0)

    def lifted_place(self, f, hand):
        # Estimate release alignment from hand FK. A compared visual signature
        # can reveal a dropped item outside the receptacle but cannot see through occlusion.
        goal = np.asarray(f["goal"])
        end = self.palm[self.tick("position"), hand]
        start = self.palm[self.tick("surround"), hand]
        offset = end - (start - np.asarray(f["center"])) - goal
        xy = float(np.linalg.norm(offset[:2]))
        self.stats["release_error_m"] = round(xy, 5)
        return clip(1.0 - max(0.0, xy - 0.65 * f["width"]) / (2.5 * f["width"]))

    def evaluate(self):
        f = self.features[0]
        z = self.pose[:, 0, 2]
        balance = clip((float(z.min() / z[0]) - 0.49) / 0.23)
        self.stats["balance"] = round(balance, 5)
        kind = f["action"]
        if kind == "pull":
            aperture, dist = self.opening(f)
            score = aperture
            if len(self.features) > 1:
                tail = self.features[-1]
                placed = self.placement(tail, dist)
                self.stats["inside_evidence"] = round(placed, 5)
                if tail["action"] == "carry":
                    grip, _ = self.transport()
                    self.stats["grip"] = round(grip, 5)
                    placed *= 0.5 + 0.5 * grip
                score = 0.48 * aperture + 0.52 * placed * aperture
        elif kind == "carry":
            grip, hand = self.transport()
            alignment = self.lifted_place(f, hand)
            self.stats["grip"] = round(grip, 5)
            score = grip * (0.6 + 0.4 * alignment)
        elif kind == "kick":
            score = self.kick(f)
        elif kind == "fold_down":
            score = self.folded(f)
        elif kind == "push":
            score = self.push(f)
        else:
            raise ValueError("unsupported practice program")
        return dict(reward=round(clip(balance * score), 7), signals=self.stats)
