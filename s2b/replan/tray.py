"""Extract a transverse item under an overhang when an overhead grasp is obstructed."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from s2b.curves import smooth
from s2b.experience import hardware, rectangles, workpieces
from s2b.experience.coupling import at, timing
from s2b.experience.recover import signal
from s2b.experience.sensitivity import cap, lag
from s2b.onboard.vision import expand, mode, normal, pixel_box, project


def profile(section, base, cover, front, along, across):
    """A wider-than-tall raised band, on the lower shelf and below a separate upper edge."""
    z = section[:, 2] - base
    chosen = section[(z > 0.023) & (z < min(0.092, cover - base - 0.060))]
    if len(chosen) < 70:
        raise ValueError("insufficient visible raised surface")
    centre = np.median(chosen @ along)
    chosen = chosen[np.abs(chosen @ along - centre) < 0.046]
    if len(chosen) < 65:
        raise ValueError("no consistent long face")
    depths = np.percentile(chosen @ along, [8, 90])
    ends = np.percentile(chosen @ across, [5, 95])
    visible = ends[1] - ends[0]
    height = float(np.percentile(chosen[:, 2], 94) - base)
    if not (0.036 < height < 0.083 and max(1.8 * height, 0.084) < visible < 0.315):
        raise ValueError("not a visible transverse object")
    if depths[1] - depths[0] > 0.067 or not -0.108 < centre - front < 0.103:
        raise ValueError("too deeply recessed, or not at the opening")
    bins = np.histogram(chosen @ across, bins=np.linspace(*ends, 9))[0]
    if np.sum(bins >= 4) < 6:
        raise ValueError("fragmented object silhouette")
    diameter = float(np.clip(height * 1.05, 0.044, 0.08))
    c = (depths[0] + diameter * 0.45) * along + ends.mean() * across
    c[2] = base + diameter * 0.5
    return c, diameter, float(visible), len(chosen)


def measure(view, box, receiver):
    b = pixel_box(box, view.rgb.shape)
    sample = view.xyz[view.mask(b)]
    if len(sample) < 150:
        raise ValueError("no visible pocket")
    centre = np.median(sample, axis=0)
    angle = normal(view, expand(b, 95, 95), centre, mode(sample[:, 2]))
    if abs(angle) > 1.10:
        raise ValueError("cannot approach across the opening")
    u, v = hardware.frame(angle)
    near = view.xyz[view.mask(expand(b, 60, 86))]
    near = near[np.abs((near - centre) @ v) < 0.135]
    layers = [
        (h, pts)
        for h, pts in rectangles.tiers(near, 0.25, 1.04, min_count=300)
        if np.ptp(pts @ v) > 0.16
        and np.ptp(np.percentile(pts @ u, [4, 96])) > 0.103
        and np.sum(abs(sample[:, 2] - h) < 0.023) > 50
    ]
    paths = []
    for base, floor in layers:
        for cover, top in layers:
            if not 0.131 < cover - base < 0.29:
                continue
            front = float(np.percentile(top @ u, 8))
            opening = float(front - np.percentile(floor @ u, 3))
            if not 0.094 < opening < 0.54:
                continue
            try:
                c, size, span, count = profile(sample, base, cover, front, u, v)
            except ValueError:
                continue
            uv = project(c, view.K, view.o, view.axes)
            if (
                np.any(uv < b[:2] - 7)
                or np.any(uv > b[2:] + 7)
                or cover - base - size < 0.077
                or not 0.37 < c @ u < 1.35
            ):
                continue
            paths.append((c, base, cover, size, span, count, front))
    if len(paths) != 1:
        raise ValueError("no unique transverse item between distinct levels")
    c, base, cover, width, span, count, lip = paths[0]
    r = pixel_box(receiver, view.rgb.shape)
    g = workpieces.receptacle(view, r, {"support": base})
    if not (
        np.isfinite(g).all()
        and 0.065 < g[2] - base < 0.46
        and g[2] > cover - 0.022
        and -0.22 < (g - c) @ u < 0.25
        and abs((g - c) @ v) < 0.38
    ):
        raise ValueError("cannot reach receiving area above the tray")
    approach = choose_side(view.xyz, c, u, v)
    return {
        "center": c.tolist(),
        "goal": g.tolist(),
        "width": width,
        "length": span,
        "angle": float(angle),
        "support": float(base),
        "cover": float(cover),
        "lip": lip,
        "approach_side": approach,
        "feature_points": count,
        "box": b.tolist(),
        "goal_box": r.tolist(),
    }


def choose_side(points, centre, u, v):
    """Avoid the near, protruding front. Estimate side obstacles from the same three RGB views."""
    d = points - centre
    near = points[(d @ u > -0.57) & (d @ u < 0.23) & (points[:, 2] > 0.095) & (points[:, 2] < 1.42)]
    cost = {}
    for sign in (1, -1):
        y = ((near - centre) @ v) * sign
        obstacle = near[(y > 0.285) & (y < 0.74)]
        cost[sign] = len(np.unique(np.floor(obstacle / 0.044), axis=0))
    side = min(cost, key=cost.get)
    if cost[side] > 70:
        raise ValueError("neither approach lane clear")
    return side


def make(f):
    """Slide open fingers under the upper plane, close, retreat horizontally, only then lift."""
    m = hardware.Motion(f)
    goal = np.array(f["goal"])
    side = -f["approach_side"]
    hand = "left" if side > 0 else "right"
    base = f["support"]
    # Offset before advancing so neither knee sweeps through the front lip.
    turn = np.degrees(np.arctan2(0.31, 0.32)) * side
    lane = m.relative(-0.182, -0.398 * side)
    entry = lane - 0.424 * m.u
    for name, place, yaw in (("sidestep", entry, m.yaw), ("approach", lane, m.yaw + turn)):
        m.p.walk(
            name,
            [*place[:2], yaw],
            rise=0.05,
            period=0.58,
            tau=0.26,
            lead="right" if side > 0 else "left",
            swing=0.018,
        )
    low = np.clip((0.79 - base) / 0.43, 0.0, 1.0)
    bend = 26 + 26 * low
    drop = 0.048 + 0.188 * low
    grasp = [0.37, 1.13, 1.18, 1.18, 1.18, 1.18]
    ready = [0.01, 1.13, 0.03, 0.03, 0.03, 0.03]
    roll = side * 87
    z = 0.027
    limit = f["lip"] - m.c @ m.u
    outside = float(np.clip(limit - 0.13, -0.22, -0.14))
    m.pose(
        "raise",
        1.32,
        hand,
        m.relative(-0.262, 0.03 * side, 0.28),
        roll * 0.68,
        0,
        0,
        bend * 0.50,
        0,
        ready,
        drop * 0.48,
    )
    m.pose(
        "above", 1.08, hand, m.relative(outside, 0, 0.215), roll, 8, 0, bend * 0.78, 0, ready, drop * 0.81
    )
    m.pose(
        "inspect", 1.33, hand, m.relative(outside, 0.01 * side, z + 0.016), roll, 5, 0, bend, 0, ready, drop
    )
    m.pose(
        "lower_inside", 0.68, hand, m.relative(outside, 0.01 * side, z), roll, 9, 0, bend, 0, ready, drop
    )
    m.pose(
        "enter", 1.50, hand, m.relative(-0.025, 0.01 * side, z + 0.008), roll, 6, 0, bend, 0, ready, drop
    )
    m.pose("seat", 1.04, hand, m.relative(-0.024, 0.01 * side, z), roll, 4, 0, bend, 0, ready, drop)
    m.p.pose("grasp", 1.10, **{hand + "_hand": grasp})
    m.pose(
        "extract", 1.50, hand, m.relative(outside, 0.01 * side, z + 0.01), roll, 5, 0, bend, 0, grasp, drop
    )
    lift = m.relative(outside, 0.01 * side, 0.224)
    m.pose("lift", 1.33, hand, lift, roll, 4, 0, bend * 0.80, 0, grasp, drop * 0.80)
    mid = lift.copy()
    mid[2] = goal[2] + 0.189
    m.pose("transport", 1.42, hand, mid, roll, 2, 0, 20, 0, grasp, 0.039)
    end = goal - 0.065 * m.u + 0.01 * side * m.v + [0, 0, 0.157]
    m.pose("position", 1.76, hand, end, roll, 8, 0, 32, side * 8, grasp, 0.05)
    m.p.pose("release", 1.22, **{hand + "_hand": ready})
    m.pose("withdraw", 1.40, hand, mid, roll, 0, 0, 12, 0, ready, 0.01)
    m.p.wait("observe", 0.58)
    cmd = timing(m.p.finish(), opposition=1.13)
    return cmd, (0 if side > 0 else 1)


class Grip:
    """Keep servo corrections local to acquisition. Obtain real finger feedback before transfer."""

    def __init__(self, cmd, f, hand):
        self.h = hand
        self.f = f
        self.samples = deque(maxlen=14)
        self.looks = set()
        self.changes = []

    def __call__(self, cmd, i, odom, q, rgb, lens):
        self.samples.append(lag(q, cmd.fingers[i], self.h))
        if i in (at(cmd, "grasp"), at(cmd, "lift"), at(cmd, "transport")):
            state, load = signal(self.samples)
            self.changes.append(
                {
                    "tick": i,
                    "event": "retention",
                    "phase": next(name for name in ("grasp", "lift", "transport") if i == at(cmd, name)),
                    "state": state,
                    "load": load,
                }
            )
        if i not in (at(cmd, "inspect"), at(cmd, "enter")):
            return
        w = odom.poses[2 + self.h]
        s = 1 - 2 * self.h
        centre = w[:3] + Rotation.from_quat(w[3:], scalar_first=True).apply([0.14, -s * 0.052, 0.01])
        hit = at(cmd, "seat")
        estimate = centre + cmd.ref[hit, 2 + self.h, :3] - cmd.ref[i, 2 + self.h, :3]
        shift = np.array(self.f["center"]) - estimate
        refine = i == at(cmd, "enter")
        shift[2] = np.clip(shift[2], -0.041, 0.026)
        shift = cap((0.64 if refine else 0.89) * shift, 0.052 if refine else 0.091)
        t = np.arange(i, len(cmd.ref))
        phase = "seat" if refine else "enter"
        mix = smooth(np.clip((t - i) / (at(cmd, phase) - i), 0, 1)) * smooth(
            np.clip((at(cmd, "lift") - t) / (at(cmd, "lift") - at(cmd, "grasp")), 0, 1)
        )
        offsets = mix[:, None] * shift
        if not refine:
            # Correct height before passing the upper edge, not at the end of insertion.
            offsets[:, 2] = (
                shift[2]
                * smooth(np.clip((t - i) / (at(cmd, "lower_inside") - i), 0, 1))
                * smooth(np.clip((at(cmd, "lift") - t) / (at(cmd, "lift") - at(cmd, "grasp")), 0, 1))
            )
        cmd.ref[i:, 2 + self.h, :3] += offsets
        cmd.check(12)
        self.changes.append({"tick": i, "event": "tray_alignment", "delta": shift.tolist()})
