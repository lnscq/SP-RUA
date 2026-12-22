"""Portable single-hand acquisition, shelf access and open container transfer. Robot coordinates only."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from s2b.curves import smooth
from s2b.locoman.motion import Path, wrap
from s2b.onboard.skills import neutral

from .contour import object_fit
from .coupling import active_hand, at, timing
from .hardware import frame


def family(f):
    """Separate workspaces by the geometry needed for extraction and transport."""
    c = np.asarray(f["center"])
    g = np.asarray(f["goal"])
    if f.get("reach_class") == "hand":
        if not 0.021 <= f["width"] <= 0.11 or not 0.052 <= f["height"] <= 0.36:
            return None
        if f["role"] == "level":
            return "raise" if g[2] > c[2] else "lower"
        if f["role"] == "drop":
            return "turn" if g[2] < f["support"] - 0.17 or np.linalg.norm(g[:2] - c[:2]) > 0.56 else "near"
        return None
    if not 0.024 <= f["width"] <= 0.081 or not 0.063 <= f["height"] <= 0.315:
        return None
    if f["support"] < 0.40:
        return "floor" if f["role"] == "lift" else None
    if f["role"] == "level":
        if np.linalg.norm((g - c)[:2]) > 0.34 or g[2] < 0.33:
            return None
        return "raise" if g[2] > c[2] else "lower"
    if f["role"] != "drop":
        return None
    if abs(g[2] - f["support"]) < 0.18 and 0.15 < np.linalg.norm((c - g)[:2]) < 0.56:
        return "near"
    if g[2] < f["support"] - 0.17 and np.linalg.norm((c - g)[:2]) < 0.86:
        return "turn" if f["height"] < 0.16 else "tall"
    return None


def make(f, config):
    """One canonical O6 enclosure with optional low or high side access."""
    f = deepcopy(f)
    c = np.asarray(f["center"])
    g = np.asarray(f["goal"])
    typ = family(f)
    if typ not in ("near", "turn", "raise", "lower", "tall"):
        raise ValueError("requires a different acquisition")
    level = typ in ("raise", "lower")
    lower_bin = typ in ("turn", "tall")
    a = f["angle"]
    if abs(a) > 0.44:
        a = float(np.arctan2(c[1], c[0]))
    u, v = frame(a)
    away = 1 if (c - g) @ v > 0 else -1
    k = config
    s = k.get("hand", 0)
    if not s:
        s = -1 if level else away
        if typ == "tall":
            s = -away
    hand = "left" if s > 0 else "right"
    a += float(k.get("heading", 0))
    if k.get("portable"):
        s = -away if lower_bin else (-1 if level else away)
        hand = "left" if s > 0 else "right"
    elif lower_bin and typ == "turn":
        a -= s * 0.38
    u, v = frame(a)
    yaw = float(np.degrees(a))
    p = Path(neutral())
    h = f["height"]
    r = f["width"] * 0.5
    distance = (0.315 if not lower_bin else 0.384) + k.get("stand", 0)
    spacing = 0.153 + k.get("spacing", 0)
    start = c - distance * u - s * spacing * v
    p.walk(
        "approach",
        [*start[:2], yaw],
        steps=max(3, int(np.ceil(max(np.linalg.norm(start[:2]) / 0.14, abs(a) / 0.23))) + 1),
        lead="left" if start[1] > 0 else "right",
        rise=0.05,
        period=0.56,
        swing=0.04,
        tau=0.26,
    )
    # Grip center is offset from the palm site. Small residuals compensate the observed tracking bias.
    zup = np.r_[0.0, 0.0, 1.0]
    low = float(np.clip((0.80 - c[2]) / 0.25, 0, 1))
    lean = float(24 + 18 * low + k.get("bend", 0))
    drop = float(0.03 + 0.125 * low)
    pitch = float(5 + 4 * low + k.get("pitch", 0))
    aim = c + (0.002 + k.get("dx", 0)) * u + s * (r + 0.004 + k.get("dy", 0)) * v
    aim[2] = c[2] + 0.012 + k.get("dz", 0) + min(0, 0.11 - h) * 0.12
    bend = [-0.014, 0.0, drop, lean, 0.0]
    preshape = [0.006, 1.1, 0.05, 0.05, 0.05, 0.05]
    grip = [float(0.34 + k.get("thumb", 0)), 1.1, *([float(1.17 + k.get("grip", 0))] * 4)]

    def pose(name, sec, xyz, *, angle=yaw, tip=0.0, roll=0.0, body=None, finger=None):
        opts = {hand: [*xyz, roll, tip, angle]}
        if body is not None:
            opts["body"] = body
        if finger is not None:
            opts[hand + "_hand"] = finger
        p.pose(name, sec, **opts)

    before = aim + s * (r + 0.062 + k.get("outside", 0)) * v + zup * 0.01
    pose(
        "preshape",
        1.27,
        before - 0.15 * u + (0.056 if level else 0.105) * zup,
        tip=2,
        body=[-0.02, 0, drop * 0.6, lean * 0.7, 0],
        finger=preshape,
    )
    pose("outside", 1.12, before, tip=pitch, body=bend)
    p.wait("inspect", 0.28)
    pose("surround", 0.88, aim, tip=pitch)
    p.wait("settle", k.get("settle", 0.23))
    p.pose("grasp", 1.18, **{hand + "_hand": grip})
    if level:
        # Leave the shelf horizontally before changing height.
        lift = aim + zup * (0.061 + k.get("rise", 0))
        pose("lift", 0.90, lift, tip=pitch, body=bend)
        retract = 0.187 + k.get("back", 0)
        outside = lift - retract * u
        pose("extract", 1.11, outside, tip=pitch, body=bend)
        up = g[2] > c[2]
        receiving = g + u * k.get("place_x", 0) + s * (r + 0.01) * v
        receiving[2] += h * 0.50 + (0.082 if up else 0.064) + k.get("place_z", 0)
        if k.get("adaptive_level"):
            low_goal = float(np.clip((0.90 - receiving[2]) / 0.52, 0, 1))
            turn = [-0.012 - 0.04 * low_goal, 0.0, 0.017 + 0.226 * low_goal, 14 + 43 * low_goal, 0]
        else:
            turn = [-0.008, 0.0, 0.02 if up else 0.152, 14 if up else 39, 0]
        target = outside.copy()
        target[2] = receiving[2] + 0.023
        pose("transport", 1.67, target, tip=0 if up else 13, body=turn)
        over = receiving + 0.034 * zup
        pose("insert", 1.12, over, tip=0 if up else 19, body=turn)
        pose("position", 0.67, receiving, tip=0 if up else 19, body=turn)
        p.pose("release", 1.2, **{hand + "_hand": preshape})
        unhook = (
            receiving
            + s * (0.087 + k.get("clear_y", 0)) * v
            + u * k.get("clear_x", 0)
            + zup * k.get("clear_z", 0)
        )
        pose(
            "unhook", k.get("untuck", 0.72), unhook, tip=(0 if up else 17) + k.get("clear_tip", 0), body=turn
        )
        pose("withdraw", 1.0, receiving + s * 0.087 * v - retract * u, tip=0 if up else 20, body=turn)
    elif lower_bin:
        lift = aim + zup * (max(0.114, 0.73 * h) + k.get("rise", 0))
        pose("lift", 1.20, lift, tip=3, body=[-0.01, 0, drop * 0.6, lean * 0.76, 0])
        mid = lift - 0.16 * u
        pose("extract", 0.97, mid, tip=2, body=[0, 0, 0, 5, 0])
        # Plan a turn about the supporting feet. No global displacement is retained in the library.
        target_yaw = float(np.arctan2(g[1] - start[1], g[0] - start[0]) - s * 0.24)
        target_yaw = a + float(wrap(target_yaw - a))
        heading = float(np.degrees(target_yaw))
        fwd, lat = frame(target_yaw)
        dest = g - (0.34 + k.get("gap", 0)) * fwd - 0.12 * s * lat
        delta = dest[:2] - start[:2]
        delta *= min(1.0, 0.24 / max(np.linalg.norm(delta), 1.0e-6))
        arc = k.get("arc", 0)
        if arc:
            # Rotate over both supporting feet. Keep the load high until clear of the support.
            twist = np.clip(np.degrees(target_yaw - a), -1.0, 1.0) * arc
            middle = mid * 0.58 + g * 0.42
            middle[2] = mid[2] + k.get("clearance", 0.012)
            middle[:2] += k.get("bow", 0) * u[:2]
            heading = yaw + np.clip(np.degrees(target_yaw - a), -1.0, 1.0) * k.get("wrist_turn", 60.0)
            fwd, lat = frame(np.radians(heading))
            pose(
                "transport",
                1.35,
                middle,
                angle=(heading + yaw) * 0.5,
                tip=2,
                body=[0, 0, 0.0, 7, twist * 0.57],
            )
        else:
            if k.get("step_delta"):
                delta += k["step_delta"] * fwd[:2]
            p.walk(
                "transport",
                [*list(start[:2] + delta), heading],
                arms="fixed",
                rise=0.04,
                tau=0.25,
                period=0.51,
                steps=max(3, int(np.ceil(max(abs(target_yaw - a) / 0.32, np.linalg.norm(delta) / 0.09))) + 1),
            )
        aim = g + fwd * k.get("place_x", 0) + s * (r + 0.011) * lat
        aim[2] = max(0.79, g[2] + h * 0.72 + 0.12) + k.get("place_z", 0)
        if arc:
            sign = np.sign(twist)
            aim += k.get("place_y", 0) * s * lat
            pose(
                "position",
                1.65,
                aim,
                tip=k.get("tip", 6.0),
                angle=heading,
                body=[
                    -0.01,
                    sign * k.get("lean", 0.025),
                    0.045,
                    k.get("bow_down", 24.0),
                    twist,
                    -sign * k.get("roll", 9.0),
                ],
            )
        else:
            pose("position", 1.3, aim, tip=6, angle=heading, body=[-0.01, 0, 0.045, 26, 0])
        p.pose("release", 1.36, **{hand + "_hand": preshape})
        pose("withdraw", 1.1, aim - 0.135 * fwd + 0.135 * s * lat + 0.048 * zup, angle=heading, tip=5)
    else:
        target_height = max(aim[2] + h, g[2] + 0.65 * h + 0.07) + 0.046 + k.get("rise", 0)
        lift = aim.copy()
        lift[2] = target_height
        pose("lift", 1.23, lift, tip=pitch, body=[-0.01, 0, drop * 0.6, lean * 0.76, 0])
        goal = (
            g + (-0.041 + k.get("place_x", 0)) * u + (s * (r + 0.015) - s * 0.039 + k.get("place_y", 0)) * v
        )
        goal[2] = target_height + 0.024 + k.get("place_z", 0)
        turn = float(np.clip(np.degrees(np.arctan2((goal - c) @ v, 0.56)), -33, 33) - s * 6)
        pose("transport", 1.2, 0.5 * (lift + goal) - 0.035 * u, body=[0, 0, drop * 0.6, lean, turn * 0.5])
        pose("position", 1.55, goal, angle=yaw + turn * 0.5, body=[0.018, 0, drop, min(lean + 14, 45), turn])
        p.pose("release", 1.18, **{hand + "_hand": preshape})
        pose("withdraw", 1.2, goal - 0.17 * u + s * 0.15 * v + 0.03 * zup)
    p.wait("observe", 0.75)
    cmd = timing(
        p.finish(), opposition=k.get("opp", 1.15), grasp_time=k.get("dwell", 2.52), release_time=2.57
    )
    if k.get("release_opp") is not None:
        a = 0 if s == 1 else 6
        j = at(cmd, "position")
        cmd.fingers[j:, a + 1] = k["release_opp"]
        cmd.fingers[j:, a + 2 : a + 6] = 0.0
    if k.get("portable") and len(cmd.ref) > 1060 and not level:
        movable = sum(
            b - a
            for key, (a, b) in cmd.phases.items()
            if key not in ("grasp", "release", "settle", "inspect")
        )
        scale = min(1.40, movable / max(0.1, movable - (len(cmd.ref) / 50 - 20.5)))
        cmd = pace(cmd, scale)
    elif k.get("pace"):
        cmd = pace(cmd, k["pace"])
    if k.get("deposit"):
        from .coupling import stretch

        before = at(cmd, "position")
        cmd = stretch(cmd, {"position": k.get("descent", 0.93)})
        if k.get("delay"):
            stop = at(cmd, "position") + int(k.get("settling", 0))
            cmd.fingers[before:stop] = cmd.fingers[before - 1]
    return cmd


def pace(cmd, speed):
    """Speed up unloaded arm motion and approach while preserving O6 closing and opening time."""
    from s2b.rua.retarget import resample
    from s2b.sim import Command

    batches = []
    digits = []
    phases = {}
    tick = 0
    for key, (a, b) in cmd.phases.items():
        i, j = round(50 * a), round(50 * b)
        ratio = speed if key not in ("grasp", "release", "settle", "inspect") else 1.0
        n = max(1, round((j - i) / ratio))
        batch = resample(cmd.ref[i : j + 1], n + 1)
        batch[:, :, 3:] /= np.linalg.norm(batch[:, :, 3:], axis=2, keepdims=True)
        batches.append(batch[:-1])
        digits.append(resample(cmd.fingers[i : j + 1], n + 1)[:-1])
        phases[key] = [tick / 50, (tick + n) / 50]
        tick += n
    ref = np.concatenate([*batches, cmd.ref[-1:]])
    return Command(ref, np.vstack([*digits, cmd.fingers[-1:]]), np.zeros(len(ref)), phases)


class Alignment:
    """Precontact hand-eye correction. Only current arm encoders and an onboard frame enter the residual."""

    def __init__(self, cmd, f, params):
        self.f = f
        self.h = active_hand(cmd)
        self.s = 1 if self.h == 0 else -1
        self.k = params
        self.target = np.array(f["center"])
        self.looks = {at(cmd, "inspect")}
        self.changes = []

    def __call__(self, cmd, i, odom, q, rgb, lens):
        if self.k.get("deposit"):
            self.on_release(cmd, i, odom, q)
        if i != at(cmd, "inspect"):
            return
        delta = np.zeros(3)
        detail = {}
        if self.k.get("gain", 0.0) > 0:
            o, a = odom.camera(lens)
            try:
                pred = object_fit(self.f, rgb, lens.K, o, a, self.k.get("search", 0.070))
                visual = np.array(pred["center"]) - self.target
                detail.update(fit=pred)
                if pred["score"] >= self.k.get("min_score", 0.68) and np.linalg.norm(visual) < self.k.get(
                    "gate", 0.085
                ):
                    self.target += visual * np.array([1.0, 1.0, 0.38])
            except ValueError:
                pass
            # Transfer the tracking bias at the pregrasp waypoint to the nearby enclosure waypoint.
            wr = odom.poses[self.h + 2]
            r = Rotation.from_quat(wr[3:], scalar_first=True)
            r0 = cmd.ref[i, self.h + 2, :3]
            center = wr[:3] + cmd.ref[at(cmd, "surround"), self.h + 2, :3] - r0
            off = np.array(
                [0.140 + self.k.get("grip_x", 0.0), -self.s * (0.051 + self.k.get("grip_y", 0.0)), 0.012]
            )
            target = self.target - r.apply(off)
            error = target - center
            delta = self.k["gain"] * error
            delta *= min(1.0, self.k.get("cap", 0.065) / max(np.linalg.norm(delta), 1.0e-8))
            delta[2] = np.clip(delta[2], -0.023, 0.030)
            t = np.arange(len(cmd.ref))
            ramp = smooth(np.clip((t - i) / max(1, at(cmd, "surround") - i), 0, 1))
            fade = smooth(
                np.clip((at(cmd, "transport") - t) / (at(cmd, "transport") - at(cmd, "lift")), 0, 1)
            )
            cmd.ref[:, self.h + 2, :3] += delta * (ramp * fade)[:, None]
        self.changes.append(dict(tick=i, delta=delta.tolist(), **detail))

    def on_release(self, cmd, i, odom, q):
        """Use actual wrist attitude under load. Lower gently before opening a stalled grip."""
        if i == at(cmd, "grasp"):
            self.initial = odom.poses[2 + self.h].copy()
        end = at(cmd, "position")
        start = end - round(self.k.get("descent", 0.93) * 50)
        if i != start:
            return
        a = 6 * self.h
        lag = cmd.fingers[i, a + 2 : a + 6] - q[a + 2 : a + 6]
        load = float(np.std(lag) + 0.12 * np.mean(abs(lag)))
        if load < self.k.get("threshold", 0.0004):
            self.changes.append(dict(tick=i, load=load, lowered=False))
            return
        hand = 2 + self.h
        wr = odom.poses[hand]
        r = Rotation.from_quat(wr[3:], scalar_first=True)
        r0 = Rotation.from_quat(self.initial[3:], scalar_first=True)
        upright = (r * r0.inv()).apply([0, 0, 1])
        dr = np.cross(upright, [0.0, 0.0, 1.0]) * self.k.get("vertical", 1.0)
        dr *= min(1.0, 0.38 / max(0.001, np.linalg.norm(dr)))
        offset = np.array([0.140, -self.s * 0.052, 0.013])
        center = wr[:3] + (Rotation.from_rotvec(dr) * r).apply(offset)
        dest = np.array(self.f["goal"])
        dest[2] += self.f["height"] * 0.5 + self.k.get("gap_z", 0.016)
        if self.k.get("arc") and self.f["role"] == "drop":
            dest[2] = center[2] + self.k.get("trim_z", 0.0)
        inc = dest - center
        inc[2] = np.clip(inc[2], -0.115, 0.020)
        inc[:2] *= min(self.k.get("xy", 0.70), 0.085 / max(np.linalg.norm(inc[:2]), 0.001))
        inc *= self.k.get("deposit", 1.0)
        if self.k.get("roll_trim") is not None:
            dr += r.apply([self.k["roll_trim"], self.k["tip_trim"], 0.0])
        idx = np.arange(i, len(cmd.ref))
        ramp = smooth(np.clip((idx - i) / max(1, end - i - 6), 0, 1)) * smooth(
            np.clip((at(cmd, "withdraw") - idx) / 40.0, 0, 1)
        )
        cmd.ref[i:, hand, :3] += inc * ramp[:, None]
        current = Rotation.from_quat(cmd.ref[i:, hand, 3:], scalar_first=True)
        cmd.ref[i:, hand, 3:] = (Rotation.from_rotvec(ramp[:, None] * dr) * current).as_quat(
            scalar_first=True
        )
        # Delay the long fingers by a bounded amount. The thumb can then uncage first.
        wait = int(self.k.get("stagger", 0))
        start = end + int(self.k.get("settling", 0))
        if wait > 0:
            cmd.fingers[start : start + wait, a + 2 : a + 6] = cmd.fingers[start - 1, a + 2 : a + 6]
        self.changes.append(dict(tick=i, load=load, lowered=True, shift=inc.tolist(), rotation=dr.tolist()))
