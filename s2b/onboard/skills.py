"""Object-relative motor primitives for a floating base and coupled hands.

A learned entry consists solely of normalized residuals on the primitive.
The coordinates, goal and approach heading must be observed on every use.
"""

from functools import lru_cache

import numpy as np

from s2b.locoman.motion import Path

from .body import robot

PARAMS = {
    "fold_down": ("reach", "along", "side", "depth", "roll", "pitch", "travel", "bend"),
    "push": ("reach", "along", "side", "depth", "width", "travel", "steer", "stride"),
    "pull": ("reach", "along", "side", "depth", "roll", "pitch", "travel", "bend"),
    "carry": (
        "reach",
        "along",
        "side",
        "depth",
        "pitch",
        "bend",
        "grip",
        "thumb",
        "lift",
        "place_x",
        "place_y",
        "turn",
    ),
    "sweep": ("along", "side", "depth", "pitch", "reach", "travel", "roll", "bend"),
    "kick": ("side", "travel", "steer", "stride", "swing", "speed"),
}


def layout(features):
    return [str(i) + "/" + key for i, f in enumerate(features) for key in PARAMS[f["action"]]]


def signature(features):
    return "+".join(f["action"] for f in features)


def settings(features, weights):
    if set(weights) != set(layout(features)):
        raise ValueError("incompatible primitive")
    if not all(type(v) in (float, int) and -1 <= v <= 1 for v in weights.values()):
        raise ValueError("bounded numeric parameters only")
    return [{k: weights[str(i) + "/" + k] for k in PARAMS[f["action"]]} for i, f in enumerate(features)]


@lru_cache(1)
def neutral():
    return robot()


class Builder:
    def __init__(self, features, weights):
        self.features = features
        self.knobs = settings(features, weights)
        self.p = Path(neutral())
        self.f = features[0]
        self.angle = self.f["angle"]
        self.head = np.degrees(self.angle)
        self.fwd = np.array([np.cos(self.angle), np.sin(self.angle), 0.0])
        self.lat = np.array([-np.sin(self.angle), np.cos(self.angle), 0.0])
        self.arm = self.p.p.reach.mean()
        self.hand = self.p.p.palm[0, 0]
        self.marks = []
        self.actions = []
        self.opening = None

    def relative(self, base, forward=0.0, left=0.0, up=0.0):
        return np.asarray(base) + forward * self.fwd + left * self.lat + np.array([0, 0, up])

    def pose(self, xyz, roll=0.0, pitch=0.0, twist=0.0):
        return [*xyz, roll, pitch, twist + self.head]

    def move(self, name, sec, **opts):
        self.p.pose(name, sec, **opts)
        self.actions.append(dict(name=name, op="pose", sec=sec, **opts))

    def walk(self, name, point, **opts):
        to = [*point[:2], self.head]
        self.p.walk(name, to, **opts)
        self.actions.append(dict(name=name, op="walk", to=to, **opts))

    def mark(self):
        phase = next(reversed(self.p.phases))
        self.marks.append((phase, self.p.ticks))

    def side(self, f):
        # The compiler resolves a two-hand request on a narrow part to the
        # nearer free hand. It cannot fit two palms on one small grip.
        if f["tool"] in ("left", "right"):
            return 1 if f["tool"] == "left" else -1
        if len(self.features) > 1 and f is self.features[0]:
            other = self.features[1]
            if other["tool"] in ("left", "right"):
                return 1 if other["tool"] == "right" else -1
            return -1 if np.dot(other["center"], self.lat) > 0 else 1
        return 1 if np.dot(f["center"], self.lat) > 0 else -1

    def stance(self, f, k, arm_y=0.0, distance=1.0):
        d = self.arm * (distance + 0.18 * k["reach"])
        dest = self.relative(f["center"], -d, -arm_y)
        steps = max(3, int(np.ceil(max(np.linalg.norm(dest[:2]) / 0.14, abs(self.angle) / 0.23))) + 1)
        self.walk(
            "approach",
            dest,
            steps=steps,
            lead="left" if dest[1] > 0 else "right",
            rise=0.05,
            period=0.56,
            swing=0.04,
            tau=0.26,
        )
        self.mark()

    def fold_down(self, f, k):
        c = np.array(f["center"])
        w = f["width"]
        h = f["height"]
        sign = self.side(f)
        hand = "left" if sign == 1 else "right"
        self.stance(f, k, sign * 0.075, 1.02)
        top = self.relative(c, 0.025 + 0.06 * k["along"], w * (sign * 0.14 + 0.18 * k["side"]), h / 2)
        r = sign * (68 + 19 * k["roll"])
        pitch = 21 + 18 * k["pitch"]
        reach = [-0.025, 0, 0.055, 31 + 8 * k["bend"], 0.0]
        self.move(
            "clearance",
            1.05,
            body=[-0.01, 0, 0.02, 17, 0],
            **{hand: self.pose(self.relative(top, -0.19, 0, 0.105), r, 0)},
        )
        self.move("over", 1.0, body=reach, **{hand: self.pose(self.relative(top, 0, 0, 0.105), r, 4)})
        self.move(
            "engage",
            0.64,
            body=reach,
            **{hand: self.pose(self.relative(top, 0, 0, 0.025 + 0.06 * k["depth"]), r, pitch)},
        )
        self.mark()
        self.move(
            "arc",
            1.08,
            body=reach,
            **{hand: self.pose(self.relative(top, -h * 0.81, 0, -0.38 * h), r, pitch)},
        )
        end = self.relative(top, -h * (1.0 + 0.2 * k["travel"]), 0, -h + 0.027 + 0.03 * k["depth"])
        self.move("flatten", 1.0, body=[-0.025, 0, 0.09, 34, 0], **{hand: self.pose(end, r, 9)})
        self.move("withdraw", 0.79, **{hand: self.pose(self.relative(end, -0.05, 0, 0.14), r, 0)})
        self.mark()

    def push(self, f, k):
        c = np.array(f["center"])
        self.stance(f, k, 0.06 * k["side"], 0.88)
        width = self.arm * (0.38 + 0.13 * k["width"])
        p = self.relative(c, 0.045 * k["along"], 0, 0.045 * k["depth"])
        hands = {h: self.pose(self.relative(p, 0, s * width), 0, 7) for h, s in [("left", 1), ("right", -1)]}
        self.move("both_palms", 1.25, body=[-0.015, 0, 0.02, 12, 0], **hands)
        self.mark()
        dist = np.linalg.norm((np.array(f["goal"]) - c)[:2]) if f["goal"] is not None else 2.4 * self.arm
        dest = self.relative(np.r_[self.p.xy, 0], dist * (1.0 + 0.29 * k["travel"]), dist * 0.12 * k["steer"])
        self.head += k["steer"] * 6
        self.walk(
            "drive",
            dest,
            arms="fixed",
            steps=int(np.ceil(dist / (0.132 + 0.014 * k["stride"]))) + 2,
            period=0.59,
            rise=0.055,
            tau=0.26,
        )
        self.mark()

    def kick(self, f, k):
        if f["goal"] is None:
            raise ValueError("foot drive requires a visible destination")
        center = np.array(f["center"])
        target = np.array(f["goal"])
        q = np.clip(center @ self.fwd / (target @ self.fwd), 0.1, 0.9)
        across = center @ self.lat
        turn = (across + 0.09 * k["side"]) / q
        distance = np.linalg.norm(target[:2]) + f["width"] * (0.85 + 1.3 * k["travel"])
        dest = self.relative([0.0, 0.0, 0.0], distance, turn + 0.13 * k["steer"])
        self.head = np.degrees(np.arctan2(dest[1], dest[0]))
        steps = max(4, int(np.ceil(distance / (0.138 + 0.014 * k["stride"]))) + 1)
        self.walk(
            "drive",
            dest,
            steps=steps,
            period=0.57 + 0.06 * k["speed"],
            rise=0.06 + 0.018 * k["swing"],
            width=0.093,
            tau=0.255,
            lead="left" if across > 0 else "right",
        )
        self.mark()

    def pull(self, f, k):
        sign = self.side(f)
        h = "left" if sign == 1 else "right"
        self.stance(f, k, sign * 0.045, 0.79)
        center = np.array(f["center"])
        aim = self.relative(
            center,
            self.hand * (0.47 + 0.49 * k["along"]),
            f["width"] * 0.35 * k["side"],
            self.hand * (0.67 + 0.41 * k["depth"]),
        )
        pitch = 63 + 19 * k["pitch"]
        r = sign * (3 + 34 * k["roll"])
        lower = [-0.025, 0, 0.135, 40 + 6 * k["bend"], 0.0]
        self.move(
            "above_grip",
            1.2,
            body=[-0.03, 0, 0.1, 35, 0],
            **{h: self.pose(self.relative(aim, -0.06, 0, 0.13), r, 38, -sign * 13)},
        )
        self.move("engage", 1.03, body=lower, **{h: self.pose(aim, r, pitch, -sign * 10)})
        self.mark()
        travel = self.arm * (0.49 + 0.15 * k["travel"])
        end = self.relative(aim, -travel, 0, 0.005)
        self.move("draw", 1.35, body=[-0.038, 0, 0.14, 35, 0], **{h: self.pose(end, r, pitch, -sign * 10)})
        self.move("unhook", 0.8, **{h: self.pose(self.relative(end, -0.02, 0, 0.145), r, 50)})
        self.move("clear_grip", 0.86, **{h: self.pose(self.relative(end, -0.05, 0.21 * sign, 0.135), r, 33)})
        self.mark()
        self.opening = self.relative(center, -travel * 0.5, 0, f["height"])

    def sweep(self, f, k):
        if self.opening is None and f["goal"] is None:
            raise ValueError("no sweep destination")
        if not self.actions:
            self.stance(f, k)
        s = self.side(f)
        h = "left" if s > 0 else "right"
        c = np.array(f["center"])
        dest = self.opening if f["goal"] is None else np.array(f["goal"])
        away = c - dest
        away[2] = 0
        away /= max(np.linalg.norm(away), 0.01)
        prep = self.relative(
            c + away * (f["width"] + 0.04 + 0.052 * k["along"]),
            0,
            0.045 * k["side"],
            f["height"] * 0.58 + 0.042 * k["depth"],
        )
        high = self.relative(prep, 0, 0, 0.13)
        up = self.relative(c, -0.08, s * 0.1, 0.18)
        lean = [-0.02, 0, 0.14, 42 + 7 * k["bend"] + 3 * k["reach"], s * -6]
        r = s * (70 + 18 * k["roll"])
        pitch = 60 + 18 * k["pitch"]
        self.move("raise_free_hand", 1.1, body=[-0.02, 0, 0.10, 34, 0], **{h: self.pose(up, s * 21, 16)})
        self.move("cross_above", 1.14, body=lean, **{h: self.pose(high, r, pitch)})
        self.move("lower", 0.9, body=lean, **{h: self.pose(prep, r, pitch)})
        self.mark()
        end = dest + away * (0.045 + 0.055 * k["travel"])
        end[2] = prep[2] - 0.02
        self.move("slide", 1.32, body=[-0.02, 0, 0.12, 35, -s * 5], **{h: self.pose(end, r, pitch)})
        self.move("release", 0.80, **{h: self.pose(self.relative(end, 0, 0, 0.12), r, 35)})
        self.mark()

    def carry(self, f, k):
        c = np.array(f["center"])
        if self.opening is not None and f["goal"] is None:
            dest = self.opening.copy()
        elif f["goal"] is not None:
            dest = np.array(f["goal"])
        else:
            raise ValueError("no release region")
        s = self.side(f)
        h = "left" if s > 0 else "right"
        if not self.actions:
            self.stance(f, k, 0.16 * s, 0.94)
        r = f["width"] / 2
        palm = self.relative(
            c,
            self.hand * (0.12 + 0.38 * k["along"]),
            s * (r + 0.028 * k["side"]),
            f["height"] * (0.10 + 0.23 * k["depth"]),
        )
        pitch = 6 + 14 * k["pitch"]
        low = np.clip((self.p.base[0, 2] - palm[2]) / 0.28, 0.0, 1.0)
        lean = 20 + 20 * low + 7 * k["bend"]
        body = [-0.014, 0, 0.03 + low * 0.10, lean, 0]
        hi = self.p.p.finger_hi[:6]
        ready = hi * np.array([0.03, 0.94, 0.08, 0.08, 0.08, 0.08])
        grip = hi * np.array(
            [0.6 + 0.32 * k["thumb"], 0.94, *([np.clip(0.8 - 3 * r + 0.21 * k["grip"], 0.33, 0.98)] * 4)]
        )
        before = self.relative(palm, 0, s * (r + 0.047), 0.01)
        self.move(
            "preshape",
            1.28,
            body=[-0.02, 0, body[2] * 0.6, lean * 0.7, 0],
            **{h: self.pose(self.relative(before, -0.15, 0, 0.105)), h + "_hand": ready.tolist()},
        )
        self.move("outside", 1.1, body=body, **{h: self.pose(before, 0, pitch)})
        self.move("surround", 0.81, **{h: self.pose(palm, 0, pitch)})
        self.mark()
        self.move("grasp", 1.22, **{h + "_hand": grip.tolist()})
        liftz = max(palm[2] + f["height"], dest[2] + f["height"] * 0.65 + 0.07) + 0.065 * k["lift"]
        lift = self.relative(palm, 0, 0, liftz - palm[2])
        self.move(
            "lift", 1.25, body=[-0.01, 0, body[2] * 0.6, lean * 0.76, 0], **{h: self.pose(lift, 0, pitch)}
        )
        self.mark()
        goal = self.relative(dest, 0.04 + 0.083 * k["place_x"], s * (r + 0.015) + 0.09 * k["place_y"])
        goal[2] = liftz + 0.024
        turn = np.clip(np.degrees(np.arctan2((goal - c) @ self.lat, 0.56)), -33, 33) + 8 * k["turn"]
        via = 0.5 * (lift + goal) - 0.035 * self.fwd
        self.move("transport", 1.2, body=[0, 0, body[2] * 0.6, lean, turn * 0.5], **{h: self.pose(via)})
        self.move(
            "position",
            1.56,
            body=[0.018, 0, body[2], min(lean + 14, 45), turn],
            **{h: self.pose(goal, 0, 0, turn * 0.5)},
        )
        self.mark()
        self.move("release", 1.18, **{h + "_hand": ready.tolist()})
        self.move("withdraw", 1.15, **{h: self.pose(self.relative(goal, -0.17, s * 0.15, 0.03))})
        self.mark()

    def finish(self):
        funcs = {
            "fold_down": self.fold_down,
            "push": self.push,
            "kick": self.kick,
            "carry": self.carry,
            "sweep": self.sweep,
            "pull": self.pull,
        }
        for f, k in zip(self.features, self.knobs, strict=True):
            funcs[f["action"]](f, k)
        self.p.wait("observe", 0.64)
        self.actions.append(dict(name="observe", op="wait", sec=0.64))
        self.mark()
        return self.p.finish(), self.actions, self.marks


def compile_skill(features, weights):
    if not features:
        if weights:
            raise ValueError("parameters without a skill")
        from .body import standby

        return standby(neutral()), [], []
    return Builder(features, weights).finish()
