"""An overhead enclosure when the drawer has revealed a reachable horizontal item."""

import numpy as np

from s2b.curves import degrees, quat, rot, smooth
from s2b.experience import hardware
from s2b.experience.coupling import at
from s2b.experience.sensitivity import cap
from s2b.locoman.motion import linpose
from s2b.replan import tray

from .pocket import match


def centre(wrist, hand):
    return wrist[:3] + rot(wrist[3:]).apply(offset(hand))


def offset(hand):
    return np.array([0.14, -(1 - 2 * hand) * 0.052, 0.010])


def descend(cmd, i, f, hand, target, odom):
    """Cross the visible rim above it, descend on the item and lift before withdrawing."""
    u, _v = hardware.frame(f["angle"])
    c = np.array(f["center"])
    if np.linalg.norm(c - target) > 0.229 or (target - c) @ u > 0.064:
        raise ValueError("inconsistent new location")
    j = hand + 2
    initial = cmd.ref[i, j]
    actual = odom.poses[j]
    bias = cap(centre(initial, hand) - centre(actual, hand), 0.064)
    bias[2] = np.clip(bias[2], -0.027, 0.018)
    side = 1 - 2 * hand
    wrist = cmd.ref[:, j].copy()
    up = np.array([0.0, 0.0, 1.0])
    last = i
    settle = 0.004
    for key, x, z, pitch, weight in [
        ("inspect", -0.021, 0.130, 25, 0.7),
        ("lower_inside", -0.008, 0.098, 30, 0.8),
        ("enter", 0.006, 0.037, 34, 1.0),
        ("seat", 0.006, settle, 34, 1.0),
        ("grasp", 0.006, settle, 34, 1.0),
        ("extract", 0.002, 0.114, 29, 0.75),
        ("lift", 0, 0.237, 19, 0.36),
        ("transport", 0, 0, 0, 0),
    ]:
        k = at(cmd, key)
        if key == "transport":
            end = cmd.ref[k, j]
        else:
            R = degrees([side * 87, pitch, np.degrees(f["angle"])])
            palm = target + x * u + z * up + bias * weight
            end = np.r_[palm - R.apply(offset(hand)), quat(R)]
        wrist[last + 1 : k + 1] = linpose(
            wrist[last : last + 1], end[None], smooth(np.linspace(0, 1, k - last + 1))
        )[1:, 0]
        last = k
    if np.linalg.norm(np.diff(wrist[i : last + 1, :3], axis=0), axis=1).max() > 0.0175:
        raise ValueError("unsafe overhead transition speed")
    cmd.ref[i + 1 : last, j] = wrist[i + 1 : last]
    cmd.check(12)


class Vertical(tray.Grip):
    def __init__(self, cmd, f, hand):
        super().__init__(cmd, f, hand)
        self.looks.update(at(cmd, "above") - n for n in [16, 8, 0])
        self.views = []
        self.target = None

    def __call__(self, cmd, i, odom, q, rgb, lens):
        a = at(cmd, "above")
        if i in (a - 16, a - 8, a):
            location = match(rgb, lens, odom, self.f)
            if location is not None:
                self.views.append(location)
            row = {
                "tick": i,
                "event": "locate_band",
                "target": location.tolist() if location is not None else None,
            }
            if i == a and len(self.views) >= 2:
                points = self.views[-2:]
                if np.linalg.norm(points[0] - points[1]) < 0.038:
                    target = np.mean(points, axis=0)
                    try:
                        descend(cmd, i, self.f, self.h, target, odom)
                        self.target = target
                        row["event"] = "vertical_entry"
                        row["target"] = target.tolist()
                    except ValueError as exc:
                        row["rejected"] = str(exc)
            self.changes.append(row)
        if self.target is None or i not in (at(cmd, "inspect"), at(cmd, "enter")):
            return super().__call__(cmd, i, odom, q, rgb, lens)
        j = 2 + self.h
        early = i == at(cmd, "inspect")
        palm = centre(odom.poses[j], self.h)
        residual = centre(cmd.ref[i, j], self.h) - palm
        if early:
            update = match(rgb, lens, odom, self.f)
            if update is not None and np.linalg.norm(update - self.target) < 0.048:
                residual += update - self.target
                self.target = update
        else:
            residual = self.target - palm + [0, 0, 0.037]
        shift = cap(0.74 * residual, 0.046 if early else 0.033)
        shift[2] = np.clip(shift[2], -0.024, 0.016)
        t = np.arange(i, len(cmd.ref))
        reach = at(cmd, "enter" if early else "seat")
        w = smooth((t - i) / (reach - i)) * smooth(
            (at(cmd, "lift") - t) / (at(cmd, "lift") - at(cmd, "grasp"))
        )
        cmd.ref[i:, j, :3] += w[:, None] * shift
        cmd.check(12)
        self.changes.append(
            {"tick": i, "event": "track_band", "delta": shift.tolist(), "palm": palm.tolist()}
        )
