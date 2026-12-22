"""Detect and interact with graspable bars, levers and loose floor objects in the startup frame."""

import re

import cv2
import numpy as np

from s2b.locoman.motion import Path
from s2b.onboard.skills import compile_skill, neutral
from s2b.onboard.vision import describe, expand, mode, normal, pixel_box


def mechanism(instruction, semantic, moves):
    """Use a mechanism only when it expresses the full instruction and has visual support."""
    words = instruction.lower()
    first = moves[0] if moves else {}
    op = semantic.get("contact")
    box = semantic.get("box") or first.get("box")
    if not box:
        return None
    if (op == "kick" or first.get("action") == "kick") and "forward" in words and not first.get("goal"):
        return "strike"
    if (
        (op == "depress" or first.get("action") in ("fold_down", "pull"))
        and re.search(r"\bpress\b", words)
        and "push" in words
    ):
        return "press"
    if "open" in words and ("close" in words or "shut" in words) and op in ("swing", "slide"):
        return "swing"
    if (
        (op == "slide" or first.get("action") == "pull")
        and re.match(r"^(?:pull|open)\b", words)
        and not re.search(r"\b(then|and|put|push|move|place|close|shut|pick|lift|take)\b", words)
    ):
        return "draw"
    return None


def frame(angle):
    return np.r_[np.cos(angle), np.sin(angle), 0.0], np.r_[-np.sin(angle), np.cos(angle), 0.0]


def drawer(view, boxes):
    estimates = []
    for b in boxes:
        if b is None:
            continue
        try:
            f = describe(view, dict(moves=[dict(action="pull", tool="both", box=b, goal=None)]))[0]
        except (ValueError, np.linalg.LinAlgError, IndexError):
            continue
        c = np.array(f["center"])
        if 0.34 < c[2] < 1.05 and 0.03 < f["height"] < 0.24 and 0.045 < f["width"] < 0.32:
            estimates.append(f)
    if estimates:
        return estimates[0]
    # If the face occupies more pixels than its handle, fit the foreground lip below the top.
    for box in boxes:
        if not box:
            continue
        b = pixel_box(box, view.rgb.shape)
        middle = 0.5 * (b[:2] + b[2:])
        cloud = view.xyz[view.mask(expand(b, 50, 68))]
        if len(cloud) < 100:
            continue
        z = cloud[(cloud[:, 2] > 0.27) & (cloud[:, 2] < 1.12), 2]
        if len(z) < 100:
            continue
        upper = mode(z)
        patch = view.xyz[view.mask(expand(b, 4, 5))]
        patch = patch[(patch[:, 2] < upper - 0.045) & (patch[:, 2] > upper - 0.165)]
        if len(patch) < 30:
            continue
        yaw = normal(view, expand(b, 60, 55), np.median(patch, 0), upper)
        u, v = frame(yaw)
        d = np.percentile(patch @ u, 10)
        lip = patch[(patch @ u) < d + 0.015]
        if len(lip) < 12:
            continue
        c = np.median(lip, 0)
        width = np.linalg.norm(
            view.intersect([b[0], middle[1]], u, d) - view.intersect([b[2], middle[1]], u, d)
        )
        if 0.36 < c[2] < 1.08 and 0.04 < width < 0.34:
            return dict(
                action="pull",
                tool="both",
                center=c.tolist(),
                goal=None,
                width=float(width),
                angle=yaw,
                height=float(upper - c[2]),
                support=upper,
                box=b.tolist(),
                feature_points=len(lip),
            )
    raise ValueError("no measured slider")


def floor(view, b):
    x, y, r, t = b
    # Refine compact foreground on a low-chroma floor.
    hsv = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV)
    bounds = np.maximum(np.floor(expand(b, 7, 7)), 0).astype(int)
    patch = hsv[bounds[1] : bounds[3], bounds[0] : bounds[2]]
    if patch.size == 0:
        raise ValueError("empty box")
    mask = (patch[:, :, 1] > 55) & (patch[:, :, 2] > 28)
    v, u = np.nonzero(mask)
    if len(u) >= 15:
        x, r = np.percentile(u, [2, 98]) + bounds[0]
        t = np.percentile(v, 99) + bounds[1]
    center = view.ground([(x + r) / 2, t])
    dist = np.linalg.norm(center[:2])
    if not 0.25 < dist < 2.6:
        raise ValueError("out of walking range")
    width = np.linalg.norm(view.ground([x, t]) - view.ground([r, t]))
    return dict(
        center=center.tolist(),
        angle=float(np.arctan2(center[1], center[0])),
        width=float(np.clip(width, 0.025, 0.25)),
        box=b.tolist(),
    )


def bar(view, b, vertical):
    if b[0] >= b[2] or b[1] >= b[3]:
        raise ValueError("invalid handle proposal")
    pts = view.xyz[view.mask(b)]
    if len(pts) < 18:
        raise ValueError("insufficient depth support")
    middle = np.median(pts, axis=0)
    # Estimate the nearby vertical backing plane robustly, independent of camera yaw.
    near = view.xyz[view.mask(expand(b, 85, 55))]
    near = near[(np.abs(near[:, 0] - middle[0]) < 0.15) & (np.abs(near[:, 2] - middle[2]) < 0.24)]
    if len(near) < 30:
        raise ValueError("backing not observed")
    pts0 = near[:: max(1, len(near) // 1200), :2]
    a = normal(view, expand(b, 80, 55), middle, middle[2])
    for _ in range(5):
        front, lat = frame(a)
        d = mode(pts0 @ front[:2], 0.01)
        band = pts0[abs(pts0 @ front[:2] - d) < 0.034]
        if len(band) < 20:
            break
        delta = (band - band.mean(0)) @ np.stack((lat[:2], front[:2]), 1)
        a -= np.clip(float(delta[:, 0] @ delta[:, 1]) / (delta[:, 0] @ delta[:, 0] + 0.01), -0.08, 0.08)
    front, lat = frame(a)
    panel = mode(pts0 @ front[:2], 0.009)
    bb = expand(b, 4, 3)
    visible = view.xyz[view.mask(bb)]
    dist = visible @ front
    protrude = visible[(dist < panel - 0.015) & (dist > panel - 0.105)]
    if len(protrude) < 15:
        raise ValueError("could not separate protruding handle")
    depth = np.percentile(protrude @ front, 32)
    pix = 0.5 * (b[:2] + b[2:])
    c = view.intersect(pix, front, depth)
    if vertical:
        h = view.intersect([pix[0], b[1]], front, depth)[2] - view.intersect([pix[0], b[3]], front, depth)[2]
        w = np.ptp([view.intersect([u, pix[1]], front, depth) @ lat for u in b[::2]])
        c[1] = np.median(protrude[:, 1])
    else:
        w = np.ptp([view.intersect([u, pix[1]], front, depth) @ lat for u in b[::2]])
        h = np.ptp([view.intersect([pix[0], v], front, depth)[2] for v in b[1::2]])
        c[2] = np.median(protrude[:, 2])
    if not (0.46 < c[2] < 1.32 and 0.3 < depth < 1.9 and 0.01 < panel - depth < 0.12):
        raise ValueError("implausible handle")
    if (vertical and h < 1.8 * w) or (not vertical and w < 1.4 * h):
        raise ValueError("handle orientation inconsistent with interaction")
    return dict(
        center=c.tolist(),
        angle=float(a),
        width=float(w),
        height=float(h),
        box=b.tolist(),
        projection=float(panel - depth),
    )


def sense(view, kind, semantic, moves):
    boxes = [semantic.get("box"), moves[0].get("box") if moves else None]
    if kind == "draw":
        return drawer(view, boxes)
    for region in boxes:
        if region is None:
            continue
        try:
            b = pixel_box(region, view.rgb.shape)
            return floor(view, b) if kind == "strike" else bar(view, b, kind == "swing")
        except (ValueError, IndexError, np.linalg.LinAlgError):
            continue
    raise ValueError("affordance not observed")


def base_weights(memory):
    record = next(row for row in memory["skills"] if row["actions"][0] == "pull")
    return {k: v for k, v in record["weights"].items() if k.startswith("0/")}


def pull(f, k, memory):
    hand = "left" if k["arm"] >= 0 else "right"
    params = base_weights(memory)
    for field, v in k.items():
        if field != "arm":
            params["0/" + field] = float(np.clip(params["0/" + field] + v, -1, 1))
    return compile_skill([dict(f, tool=hand)], params)[0]


class Motion:
    def __init__(self, f):
        self.f = f
        self.p = Path(neutral())
        self.c = np.array(f["center"])
        self.a = f["angle"]
        self.u, self.v = frame(self.a)
        self.yaw = float(np.degrees(self.a))
        self.arm = self.p.p.reach.mean()

    def relative(self, d=0, s=0, z=0):
        return self.c + d * self.u + s * self.v + np.array([0, 0, z])

    def approach(self, distance, side):
        target = self.relative(-distance, -side)
        self.p.walk(
            "approach",
            [*target[:2], self.yaw],
            rise=0.05,
            period=0.57,
            tau=0.26,
            lead="left" if target[1] > 0 else "right",
            swing=0.04,
        )

    def pose(self, name, t, hand, pos, roll=0, pitch=0, twist=0, bend=13, turn=0, grip=None, drop=0.01):
        spec = {hand: [*pos, roll, pitch, self.yaw + twist]}
        if grip is not None:
            spec[hand + "_hand"] = grip
        self.p.pose(name, t, body=[-0.01, 0, drop, bend, turn], **spec)

    def press(self, k):
        """Approach above a horizontal lever. Depress with an open palm, advance under load and walk."""
        s = 1 if k["arm"] >= 0 else -1
        hand = "left" if s == 1 else "right"
        d = self.arm * (0.93 + 0.19 * k["distance"])
        span = self.f["width"]
        self.approach(d, s * (0.115 + 0.07 * k["stance"]))
        x = -0.021 + 0.06 * k["depth"]
        y = span * 0.36 * k["side"]
        roll = s * (69 + 23 * k["roll"])
        pitch = -9 + 14 * k["pitch"]
        z = -span * (0.85 + 0.32 * k["travel"])
        bend = 12 + 10 * k["bend"]
        self.pose("raise", 1.2, hand, self.relative(-0.19, y, 0.1), roll * 0.6, -18, bend=6)
        self.pose("above", 0.86, hand, self.relative(x, y, 0.095), roll, pitch, bend=bend)
        self.pose("contact", 0.72, hand, self.relative(x, y, 0.018), roll, pitch, bend=bend)
        self.pose("depress", 0.74, hand, self.relative(x + 0.012, y, z), roll, pitch + 9, bend=bend + 6)
        self.pose("press", 0.91, hand, self.relative(x + 0.17, y, z), roll, pitch + 11, bend=bend + 15)
        goal = self.relative(0.48, -s * 0.14)
        self.p.walk("drive", [*goal[:2], self.yaw], arms="fixed", rise=0.05, period=0.59, tau=0.25)
        self.p.pose("clear", 1.25, body=[0, 0, 0, 4, 0], **{hand: "rest"})
        self.p.wait("observe", 0.65)
        return self.p.finish()

    def swing(self, k):
        """Enter behind an upright bar from one side. Draw the free edge in an arc, then push it back."""
        s = 1 if k["arm"] >= 0 else -1
        side = "left" if s == 1 else "right"
        free = "right" if s == 1 else "left"
        d = self.arm * (1.13 + 0.19 * k["distance"])
        self.approach(d, s * (0.09 + 0.1 * k["stance"]))
        z = self.f["height"] * 0.25 * k["height"]
        x = 0.04 * k["depth"]
        y = s * (0.045 + 0.035 * k["side"])
        twist = -s * (23 + 30 * k["twist"])
        bend = 15 + 9 * k["bend"]
        self.pose(
            "raise", 1.28, side, self.relative(-0.21, s * 0.12, z), 0, -5, twist * 0.35, bend=bend * 0.5
        )
        self.pose("enter", 0.98, side, self.relative(x, y + 0.038 * s, z), 0, 3, twist, bend=bend)
        self.pose("engage", 0.64, side, self.relative(x, y, z), 0, 2, twist, bend=bend)
        grip = [0.03, 0.2, *([0.92 + 0.4 * k["curl"]] * 4)]
        self.pose("hook", 1.55, side, self.relative(x, y, z), 0, 0, twist, bend=bend, grip=grip)
        radius = np.clip(self.f["height"] * 1.45, 0.27, 0.46)
        for j, (phase, theta) in enumerate([("pull", 0.45), ("rotate", 0.90), ("swing", 1.40)]):
            t = theta * (1 + 0.18 * k["travel"])
            target = self.relative(x - radius * np.sin(t), y - s * radius * (1 - np.cos(t)), z)
            self.pose(
                phase,
                0.72,
                side,
                target,
                0,
                2,
                twist - s * t * 27,
                bend=bend * (0.75 - 0.25 * j),
                turn=-s * (j + 1) * 7,
                grip=[0] * 6 if j == 2 else None,
            )
        self.pose(
            "disengage", 1.0, side, self.relative(-d + 0.1, s * 0.20, -0.17), 0, 39, 0, bend=4, grip=[0] * 6
        )
        self.p.wait("open", 0.48)
        self.pose(
            "return_hand",
            1.0,
            free,
            self.relative(-d + 0.06, -s * (radius + 0.10), 0.02),
            0,
            -11,
            s * 12,
            bend=3,
        )
        self.pose(
            "return_edge", 1.05, free, self.relative(-0.27, -s * (radius * 0.68), 0.01), 0, 0, s * 28, bend=9
        )
        self.pose(
            "close", 1.18, free, self.relative(0.08, -s * (radius * 0.38), 0), 0, 0, s * 14, bend=bend + 10
        )
        self.pose("clear", 0.95, free, self.relative(-0.22, -s * 0.29, -0.12), 0, 30, 0, bend=3)
        self.p.wait("observe", 0.65)
        return self.p.finish()

    def strike(self, k):
        """Plan the foot lane through the visually estimated object instead of aiming the pelvis at it."""
        s = 1 if k["arm"] >= 0 else -1
        distance = np.linalg.norm(self.c[:2])
        travel = 0.43 + 0.21 * k["travel"]
        side = -(0.091 + 0.051 * k["side"]) * s * (distance + travel) / max(0.25, distance)
        target = self.relative(travel, side)
        steps = max(4, int(np.ceil((distance + travel) / (0.150 + 0.028 * k["stride"]))) + 1)
        self.p.walk(
            "drive",
            [*target[:2], self.yaw],
            steps=steps,
            lead="left" if s == 1 else "right",
            period=0.53,
            rise=0.044 + 0.017 * k["rise"],
            width=0.091,
            tau=0.255,
            strike=-13 + 18 * k["pitch"],
        )
        self.p.wait("observe", 0.72)
        return self.p.finish()


def command(kind, f, k, memory):
    if kind == "draw":
        return pull(f, k, memory)
    if kind not in ("swing", "press", "strike"):
        raise ValueError("unknown interaction")
    return getattr(Motion(f), kind)(k)
