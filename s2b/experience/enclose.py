"""Bilateral palm enclosure or opposed hook lift in the observed rim frame."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from s2b.curves import smooth
from s2b.locoman.motion import Path
from s2b.onboard.skills import neutral

from .coupling import at
from .hardware import frame
from .rectangles import fit


def grip_family(f):
    if f["role"] == "carry":
        return "seat"
    if f["role"] == "level":
        return "shelf"
    if f["support"] < 0.12:
        if f["center"][2] > 0.36:
            return "crate"
        ears = f.get("ears", [])
        if len(ears) == 2 and abs(ears[0][2] - ears[1][2]) < 0.055 and f["width"] > 0.30:
            return "handles"
        return "basket"
    if f["goal"][2] > f["support"]:
        return "tray"
    return "cart"


def contact(f, style):
    c = np.array(f["center"])
    u, v = frame(f["angle"])
    w = f["width"]
    if style == "ear" and len(f["ears"]) == 2:
        center = np.mean(f["ears"], 0)
        c += center[0] * u + center[1] * v
        c[2] = center[2]
        w = f["ears"][0][1] - f["ears"][1][1]
    if style == "clamp":
        c[2] -= min(f["height"] * 0.5, 0.105)
        if f["role"] == "carry":
            c[2] = f["center"][2] - 0.065
        if "contact_ratio" in f:
            c[2] = f["center"][2] - f["height"] * f["contact_ratio"]
    return c, w


def path(f, k):
    """Separate face-normal preloading and thumb-against-fingers hooking."""
    p = Path(neutral())
    style = k.get("style", "clamp")
    hook = style != "clamp"
    c, w = contact(f, style)
    yaw = f["angle"]
    u, v = frame(yaw)
    z = np.array([0.0, 0.0, 1.0])
    heading = float(np.degrees(yaw))
    down = np.clip((0.87 - c[2]) / 0.61, 0.0, 1.0)
    x = (0.375 if not hook else 0.406) + k.get("stand", 0.0)
    loc = c - x * u + k.get("lateral", 0.0) * v
    stride = k.get("stride", 0.135)
    if np.linalg.norm(loc[:2]) > 0.074 or abs(yaw) > 0.18:
        steps = max(3, int(np.ceil(max(np.linalg.norm(loc[:2]) / stride, abs(yaw) / 0.23))) + 1)
        p.walk(
            "approach",
            [*loc[:2], heading],
            steps=steps,
            lead="left" if loc[1] > 0 else "right",
            rise=0.046,
            period=0.56,
            tau=0.255,
            swing=0.036,
        )
    else:
        p.wait("approach", 0.35)
    drop = np.clip(0.015 + down * 0.222 + k.get("drop", 0.0), 0.0, 0.337)
    bend = np.clip(16 + down * 46 + k.get("bend", 0.0) + (6 if hook else 0), 4.0, 79.0)
    retraction = k.get("hip", -0.056) * down
    bias = k.get("dx", 0.0) - (0.033 if hook else 0.0)
    target = c + u * bias + z * ((0.041 if hook else 0.007) + k.get("dz", 0.0))
    gap = (0.029 if hook else -0.043) + k.get("gap", 0.0)
    pitch = (78 if hook else 4 + 38 * down) + k.get("pitch", 0.0)
    roll = k.get("roll", 0.0)
    twist = k.get("twist", 0.0)
    ready = (
        [0.02, k.get("opp", 1.17), 0.025, 0.025, 0.025, 0.025] if hook else ["brace", k.get("brace", 0.80)]
    )
    grip = [k.get("thumb", 0.46), k.get("opp", 1.17), *([k.get("curl", 1.22)] * 4)] if hook else ready
    body = [retraction, 0.0, drop, bend, 0.0]

    def pair(
        name, sec, mid, g, angle, pose, *, hand=None, hold=None, alpha=heading, base=None, rr=roll, tw=twist
    ):
        side = frame(np.radians(alpha))[1]
        kws = dict(body=pose)
        for sign, arm in [(1, "left"), (-1, "right")]:
            point = mid + side * sign * (w * 0.5 + g)
            kws[arm] = [*point, sign * rr, angle, alpha + sign * tw]
            if hand is not None:
                kws[arm + "_hand"] = hand
        if hold is not None:
            kws["hold"] = hold
        p.pose(name, sec, **kws)

    spread = 0.012 if hook else 0.107
    elevated = 0.103 if hook else 0.016
    above = target + z * elevated
    pair(
        "open",
        1.37,
        above - 0.133 * u + 0.088 * z,
        spread + 0.025,
        min(62, pitch + 7),
        [retraction * 0.44, 0.0, drop * 0.51, bend * 0.57, 0.0],
        hand=ready,
    )
    pair("reach", 1.52, above, gap + spread if hook else spread, pitch, body)
    p.wait("inspect", 0.36)
    pair("surround", 0.96, target, gap if hook else 0.034, pitch, body)
    pair("press", 0.77, target, gap, pitch, body, hold=k.get("hold", 0))
    pair("grasp", 2.18 if hook else 0.51, target, gap, pitch, body, hand=grip)
    rise = min(0.12, max(0.068, (1.085 - target[2]) * 0.42))
    mid = target + z * rise
    loaded_gap = gap + k.get("squeeze", 0.0)
    pair("load", 1.03, mid, loaded_gap, pitch, [retraction * 0.76, 0.0, drop * 0.78, bend * 0.89, 0.0])
    up = target + u * k.get("pull", -0.024)
    up[2] = float(np.clip(target[2] + 0.31, 0.765, 1.10))
    if f["role"] == "level":
        # Keep the load slightly above its original shelf, clear of the rack above.
        up -= 0.145 * u
        up[2] = mid[2] + 0.007
    angle = pitch + k.get("angle", (-8.0 if hook else -27 * down))
    chest = [-0.012, 0.0, 0.025, 18.0 if hook else 11.0, 0.0]
    if k.get("carry_height") is not None and f["role"] != "level":
        up[2] = float(np.clip(up[2] + k["carry_height"], 0.72, 1.115))
    pair("lift", 1.98, up, loaded_gap, angle, chest)
    p.wait("steady", 0.8)
    if k.get("transfer"):
        convey(f, k, p, pair, c, loaded_gap, angle, chest, hook, ready, target, up)
    result = p.finish()
    if k.get("smooth"):
        stabilize(result, k)
    if hook:
        t = at(result, "grasp", True)
        stop = at(result, "release", True) if "release" in result.phases else len(result.ref)
        result.fingers[t:stop] = np.tile(grip, 2)
        result.fingers[:, 1::6] = k.get("opp", 1.17)
    if k.get("curl_move") and not hook:
        i = at(result, "grasp")
        j = at(result, "release", True) if "release" in result.phases else len(result.ref)
        for hand in (2, 8):
            result.fingers[i:j, hand : hand + 4] = k["curl_move"]
    return result


def stabilize(cmd, k):
    """Reduce lateral sway of the shared load. Maintain both hand orientations and the inter-hand vector."""
    from scipy.ndimage import gaussian_filter1d

    for key in ("transport", "clearance"):
        if key not in cmd.phases:
            continue
        a, b = at(cmd, key, True), at(cmd, key)
        hands = cmd.ref[a : b + 1, 2:4, :3]
        ctr = hands.mean(1)
        filtered = gaussian_filter1d(ctr, 9.5, axis=0, mode="nearest")
        t = np.arange(len(ctr))
        u = smooth(np.clip(t / 26, 0, 1)) * smooth(np.clip((len(t) - 1 - t) / 26, 0, 1))
        hands += k["smooth"] * (filtered - ctr)[:, None, :] * u[:, None, None]


def convey(f, k, p, pair, c, gap, angle, chest, hook, ready, target, up):
    """Carry a load with the torso and feet, then release sideways on the observed plane."""
    yaw = f["angle"]
    u, v = frame(yaw)
    z = np.array([0.0, 0.0, 1.0])
    role = f["role"]

    def step(name, xy, a):
        dx = xy - p.xy
        n = max(3, int(np.ceil(max(np.linalg.norm(dx) / k.get("step", 0.103), abs(a - p.yaw) / 0.208))) + 1)
        p.walk(
            name,
            [*xy, np.degrees(a)],
            steps=n,
            period=k.get("period", 0.61),
            tau=k.get("tau", 0.257),
            rise=k.get("rise", 0.044),
            arms="fixed",
            bend=0.005,
            lead="left" if dx @ v[:2] > 0 else "right",
        )

    if role == "lift":
        p.wait("observe", 1.18)
        return
    if role == "carry":
        step("transport", p.xy + u[:2] * k.get("travel", 1.27), yaw)
        p.wait("observe", 1.22)
        return
    g = np.array(f["goal"])
    at_surface = g[2] + (target[2] - f["support"]) + k.get("padding", 0.018)
    at_surface = float(np.clip(at_surface, 0.255, 1.175))
    distance = k.get("extend", 0.425)
    if role == "level":
        # Back away until the far side is clear, then change levels before returning.
        before = p.xy.copy()
        step("clearance", before - u[:2] * (f["depth"] * 0.84), yaw)
        delta = np.clip((0.89 - at_surface) / 0.55, 0.0, 1.0)
        low = [-0.03, 0.0, 0.219 * delta, 17.0 + 39.0 * delta, 0.0]
        lower = np.r_[p.xy, 0.0] + 0.338 * u + (at_surface + 0.055) * z
        pair("lower", 2.0, lower, gap, angle + 18 * delta, low)
        step("transport", before - 0.044 * u[:2], yaw)
        heading = yaw
    else:
        direction = np.arctan2(g[1] - p.xy[1], g[0] - p.xy[0])
        turn = np.arctan2(np.sin(direction - yaw), np.cos(direction - yaw))
        heading = yaw + turn * k.get("turn", 0.89)
        raised = up.copy()
        raised[2] = max(raised[2], min(1.193, at_surface + k.get("clear", 0.111)))
        raised -= k.get("retract", 0.048) * u
        pair("raise_clear", 1.48, raised, gap, angle, [0, 0, 0, 6, 0])
        a = frame(heading)[0]
        stance = g[:2] - a[:2] * distance
        if abs(turn) > 0.78:
            # Leave room to turn; otherwise the trailing arm can sweep through the original support.
            stance -= u[:2] * k.get("buffer", 0.065)
        step("transport", stance, heading)
    x, y = frame(heading)
    dest = g + x * (k.get("carry_x", 0.0) + (target - c) @ u) + y * k.get("carry_y", 0.0)
    dest[2] = at_surface
    low = np.clip((0.92 - dest[2]) / 0.56, 0, 1)
    final_body = [-0.045 * low, 0.0, 0.019 + 0.212 * low, 9.0 + 46.0 * low, 0.0]
    final_angle = angle + low * 21
    deg = float(np.degrees(heading))
    pair(
        "over", 1.52, dest + z * (0.081 if role != "level" else 0.04), gap, final_angle, final_body, alpha=deg
    )
    pair("position", 1.16, dest, gap, final_angle, final_body, alpha=deg)
    p.wait("rest", 0.48)
    pair(
        "release",
        2.43 if hook else 1.12,
        dest + z * 0.007,
        0.011 if hook else 0.071,
        final_angle,
        final_body,
        hand=ready,
        hold=0,
        alpha=deg,
    )
    pair("separate", 0.95, dest + z * (0.154 if hook else 0.033), 0.086, final_angle, final_body, alpha=deg)
    pair(
        "withdraw",
        1.2,
        dest - x * 0.171 + z * (0.082 if hook else 0.041),
        0.102,
        final_angle,
        final_body,
        alpha=deg,
    )
    p.wait("observe", 1.21)


def hands(pose, hook):
    pairs = pose[..., 2:4, :]
    shape = pairs.shape[:-1] + (3,)
    r = R.from_quat(pairs[..., 3:].reshape(-1, 4), scalar_first=True)
    x = 0.14 if hook else 0.1135
    y = 0.051 if hook else 0.019
    delta = r.apply(
        np.tile([[x, -y, 0.008 if hook else 0.0], [x, y, 0.008 if hook else 0.0]], (len(r) // 2, 1))
    )
    return pairs[..., :3] + delta.reshape(shape)


class Enclose:
    def __init__(self, cmd, f, params):
        self.f = f
        self.k = params
        self.looks = {at(cmd, "inspect")}
        self.correction = np.zeros(3)
        self.changes = []

    def __call__(self, cmd, i, odom, q, rgb, lens):
        if self.k.get("balance_gain"):
            self.balance(cmd, i, odom)
        if "over" in cmd.phases and i == at(cmd, "over") and self.k.get("land", 0.0):
            self.lower(cmd, i, odom)
        if i != at(cmd, "inspect"):
            return
        k = self.k
        f = self.f
        style = k["style"]
        hook = style != "clamp"
        measured = hands(odom.poses, hook)
        ref = hands(cmd.ref[i], hook)
        inc = ref - measured
        visual = np.zeros(3)
        record = {}
        if k.get("visual", 0.0):
            o, a = odom.camera(lens)
            prior = np.r_[f["center"], f["angle"], f["depth"], f["width"]]
            try:
                params, score = fit(rgb, lens.K, o, a, prior, span=0.087)
                if score > 0.46:
                    visual = (params - prior)[:3] * [1.0, 1.0, 0.4]
                record.update(score=score, fit=params.tolist())
            except ValueError:
                pass
        delta = inc * k.get("gain", 0.84) + visual * k.get("visual", 0.0)
        delta *= np.minimum(
            1.0, k.get("cap", 0.10) / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.0e-9)
        )
        delta[:, 2] = np.clip(delta[:, 2], -0.067, 0.034)
        t = np.arange(len(cmd.ref))
        ramp = smooth(np.clip((t - i) / max(1, at(cmd, "surround") - i), 0, 1))
        fade = smooth(np.clip((at(cmd, "lift") - t) / max(1, at(cmd, "lift") - at(cmd, "load")), 0, 1))
        envelope = ramp * (fade + (1.0 - fade) * k.get("keep", 0.45))
        cmd.ref[:, 2:4, :3] += delta[None, :, :] * envelope[:, None, None]
        self.changes.append(
            dict(tick=i, error=inc.tolist(), visual=visual.tolist(), delta=delta.tolist(), **record)
        )

    def lower(self, cmd, i, odom):
        """Correct a common placement bias while preserving the separation of the two hands."""
        hook = self.k["style"] != "clamp"
        mid = hands(odom.poses, hook).mean(0)
        planned = hands(cmd.ref[i], hook).mean(0)
        delta = (planned - mid) * self.k["land"]
        delta *= min(1.0, 0.098 / max(np.linalg.norm(delta), 1.0e-6))
        delta[2] = np.clip(delta[2], -0.045, 0.051)
        u = smooth(np.clip((np.arange(len(cmd.ref)) - i) / (at(cmd, "position") - i), 0, 1))
        cmd.ref[:, 2:4, :3] += u[:, None, None] * delta[None, None, :]
        self.changes.append(dict(tick=i, stage="level", delta=delta.tolist()))

    def balance(self, cmd, i, odom):
        """Stabilize a loaded pair during travel with only the relative forward kinematics of the two hands."""
        start = at(cmd, "steady")
        stop = at(cmd, "release", True) - 20 if "release" in cmd.phases else len(cmd.ref) - 1
        if i < start or i >= stop or (i - start) % 6 != 0:
            return
        hook = self.k["style"] != "clamp"
        p = hands(odom.poses, hook)
        d = p[0] - p[1]
        ref = hands(cmd.ref[i], hook)
        axis = ref[0] - ref[1] - 2 * self.correction
        axis[2] = 0.0
        axis /= max(0.01, np.linalg.norm(axis))
        if i == start:
            self.gap = np.clip(np.linalg.norm(d), self.f["width"] * 0.78, self.f["width"] * 1.15)
            self.locked = bool(np.linalg.norm(d) > self.f["width"] * 0.66)
            self.changes.append(dict(tick=i, stage="check_pair", locked=self.locked, gap=float(self.gap)))
        if not self.locked:
            return
        if np.linalg.norm(d) < 0.7 * self.gap:
            self.locked = False
            self.changes.append(dict(tick=i, stage="lost_support"))
            return
        error = self.gap * axis - d
        along = error @ axis
        error -= max(0.0, along) * axis
        error[2] *= self.k.get("level_gain", 0.65)
        feedback = self.k["balance_gain"] * error * 0.5
        feedback *= min(1.0, 0.05 / max(0.0001, np.linalg.norm(feedback)))
        increment = 0.34 * (feedback - self.correction)
        self.correction += increment
        t = np.arange(i, stop)
        fade = smooth(np.clip((stop - t) / 24, 0, 1))
        ramp = smooth(np.clip((t - i) / 8, 0, 1)) * fade
        cmd.ref[i:stop, 2, :3] += ramp[:, None] * increment
        cmd.ref[i:stop, 3, :3] -= ramp[:, None] * increment
