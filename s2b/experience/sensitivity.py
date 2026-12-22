"""A shared contact monitor. Treat a proposed image match as a measurement with limited trust."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from s2b.curves import smooth

from .carry import Alignment
from .contour import object_fit
from .coupling import at


def cap(x, r):
    return x * min(1.0, r / max(1.0e-7, np.linalg.norm(x)))


def lag(q, request, h):
    hand = slice(6 * h, 6 * h + 6)
    mismatch = request[hand] - q[hand]
    return float(np.std(mismatch[2:]) + 0.13 * np.mean(abs(mismatch[2:])) + 0.2 * abs(mismatch[0]))


class Guided(Alignment):
    """Observe before the hand can occlude the object and again at entry. Never chase a single large jump."""

    def __init__(self, cmd, f, params):
        super().__init__(cmd, f, params)
        self.looks |= {at(cmd, "approach")}
        self.first = None
        self.corrected = False

    def proposal(self, odom, lens, rgb):
        o, a = odom.camera(lens)
        try:
            result = object_fit(self.f, rgb, lens.K, o, a, self.k.get("search", 0.060))
        except ValueError:
            return None
        ratios = [result[q] / self.f[q] for q in ("height", "width")]
        if min(ratios) < 0.68 or max(ratios) > 1.35:
            return None
        return result

    def local(self, cmd, i, odom, photo, lens):
        k = self.k
        second = self.proposal(odom, lens, photo)
        center = self.target
        visual = np.zeros(3)
        limit = min(0.07, self.f["width"] * k.get("trust", 0.82))
        accept = "scan"
        threshold = k.get("min_score", 0.68)
        if second and self.first:
            a = np.array(self.first["center"]) - center
            b = np.array(second["center"]) - center
            if (
                min(second["score"], self.first["score"]) > threshold - 0.07
                and np.linalg.norm(a - b) < 0.029
                and np.linalg.norm(b) < limit * 1.3
            ):
                visual = 0.66 * b + 0.34 * a
                accept = "two_views"
        if accept == "scan":
            for name, measurement in [("before_hand", self.first), ("at_hand", second)]:
                if not measurement or measurement["score"] < threshold:
                    continue
                b = np.array(measurement["center"]) - center
                if np.linalg.norm(b) < limit:
                    visual = b
                    accept = name
                    break
        self.target = center + visual * np.array([1.0, 1.0, 0.38]) * k.get("sight", 1.0)
        # Separate local kinematic bias from the external correction.
        j = 2 + self.h
        wr = odom.poses[j]
        orientation = R.from_quat(wr[3:], scalar_first=True)
        ref = cmd.ref[i, j]
        extrapolated = wr[:3] + cmd.ref[at(cmd, "surround"), j, :3] - ref[:3]
        predicted = extrapolated + orientation.apply(self.offset())
        inc = self.target - predicted
        weight = k.get("gain", 0.9)
        # When a fingertip is already close to the target, further motion along the closing
        # direction can kick the workpiece away. Limit the correction in the grip frame.
        local = orientation.inv().apply(inc)
        lateral = k.get("lat_cap", 0.037)
        local[1] = np.clip(local[1], -lateral, lateral) * k.get("lat_gain", 1.0)
        local[2] = np.clip(local[2], -0.027, 0.032) * k.get("z_gain", 0.83)
        delta = cap(weight * orientation.apply(local), k.get("cap", 0.095))
        self.shift(cmd, i, at(cmd, "surround"), delta)
        self.changes.append(
            dict(
                tick=i,
                event="localize",
                source=accept,
                approach=self.first,
                inspect=second,
                visual=visual.tolist(),
                target=self.target.tolist(),
                inc=inc.tolist(),
                delta=delta.tolist(),
            )
        )

    def offset(self):
        return np.array(
            [
                0.140 + self.k.get("grip_x", 0.0),
                -self.s * (0.051 + self.k.get("grip_y", 0.0)),
                0.012 + self.k.get("grip_z", 0.0),
            ]
        )

    def shift(self, cmd, i, j, delta):
        t = np.arange(i, len(cmd.ref))
        u = smooth(np.clip((t - i) / max(j - i, 1), 0, 1))
        fade = smooth(np.clip((at(cmd, "transport") - t) / (at(cmd, "transport") - at(cmd, "lift")), 0, 1))
        cmd.ref[i:, 2 + self.h, :3] += (u * fade)[:, None] * delta

    def __call__(self, cmd, i, odom, q, rgb, lens):
        if i == at(cmd, "approach"):
            self.first = self.proposal(odom, lens, rgb)
        if i == at(cmd, "inspect"):
            self.local(cmd, i, odom, rgb, lens)
        if i == at(cmd, "surround") and self.k.get("fine", 0.0):
            wr = odom.poses[2 + self.h]
            orientation = R.from_quat(wr[3:], scalar_first=True)
            estimate = wr[:3] + orientation.apply(self.offset())
            inc = self.target - estimate
            load = lag(q, cmd.fingers[i], self.h)
            # Do not force a second move on a blocked hand.
            active = load < 0.004 and np.linalg.norm(inc) < 0.085
            delta = cap(inc * self.k["fine"], 0.029) if active else inc * 0.0
            self.shift(cmd, i, at(cmd, "settle"), delta)
            self.changes.append(dict(tick=i, event="preclose", load=load, shift=delta.tolist()))
        if i in (at(cmd, "grasp"), at(cmd, "lift"), at(cmd, "transport")):
            load = lag(q, cmd.fingers[i], self.h)
            self.changes.append(dict(tick=i, event="check_hold", load=load, retained=bool(load > 0.0025)))
        if self.k.get("deposit"):
            self.on_release(cmd, i, odom, q)
