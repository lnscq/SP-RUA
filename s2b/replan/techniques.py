"""Alternative approaches when geometry or available time invalidates the nominal technique."""

import numpy as np

from s2b.curves import smooth
from s2b.experience import hardware
from s2b.experience.coupling import at
from s2b.locoman.motion import linpose
from s2b.rua.retarget import resample
from s2b.sim import Command
from s2b.subgoal.motion import tip_residual


def compact_sweep(cmd, budget):
    """Raise the free arm during withdrawal. Never shorten steps, hook contact or the slide.

    Merge only motions of opposite arms. Keep both feet still and do not enter the new
    workspace until after the opening check at clear_grip.
    """
    if len(cmd.ref) <= budget:
        return cmd
    a, b, c, d = [at(cmd, name) for name in ("draw", "clear_grip", "raise_free_hand", "cross_above")]
    h = 2 + int(
        np.argmax(np.linalg.norm(cmd.ref[at(cmd, "engage"), 2:4, :3] - cmd.ref[a, 2:4, :3], axis=1))
    )
    other = 5 - h
    if (
        not np.allclose(cmd.ref[a : b + 1, other], cmd.ref[a, other], atol=1e-6)
        or not np.allclose(cmd.ref[b : c + 1, h], cmd.ref[b, h], atol=1e-6)
        or not np.allclose(cmd.ref[a : d + 1, 4:], cmd.ref[a, 4:], atol=0.001)
        or np.max(np.abs(cmd.fingers)) > 1.0e-5
    ):
        raise ValueError("no independent free hand for parallel preparation")
    # Keep the first arm's hook and exit, lift the second wrist fully before crossing.
    rr = cmd.ref[: b + 1].copy()
    count = c - b
    if b - count < a:
        raise ValueError("insufficient time to clear grip")
    rr[b - count : b + 1, other] = cmd.ref[b : c + 1, other]
    if np.min(np.linalg.norm(rr[a:, 2, :3] - rr[a:, 3, :3], axis=1)) < 0.155:
        raise ValueError("wrists too close for parallel movement")
    # Only interpolate the trunk, since both wrists are in their correct positions.
    start = rr[-1].copy()
    settle = linpose(start, cmd.ref[c], np.linspace(0.0, 1.0, 7))[1:]
    chunks = [rr, settle]
    phases = {k: span for k, span in cmd.phases.items() if round(50 * span[1]) <= b}
    t = b + len(settle)
    phases["raise_free_hand"] = [b / 50, t / 50]
    # Shorten only noncontact movements within a fixed rate limit. Retain an observation dwell.
    for name in ("cross_above", "lower", "slide", "release", "observe"):
        i, j = at(cmd, name, True), at(cmd, name)
        n = j - i
        if name == "observe":
            n = min(n, 12)
        elif name in ("cross_above", "lower", "release"):
            n = round(n / 1.21)
        block = resample(cmd.ref[i : j + 1], n + 1)
        block[:, :, 3:] /= np.linalg.norm(block[:, :, 3:], axis=2, keepdims=True)
        chunks.append(block[1:])
        phases[name] = [t / 50, (t + n) / 50]
        t += n
    r = np.concatenate(chunks)
    new = Command(r, np.zeros((len(r), 12)), np.zeros(len(r)), phases)
    new.check(12)
    if not np.allclose(r[-1], cmd.ref[-1], atol=1e-6):
        raise ValueError("short motion did not reach released pose")
    return new


def low_bar(f, hand_sign):
    """Re-enter a low projecting vertical handle with a lowered stance and a side hook."""
    m = hardware.Motion(f)
    s = hand_sign
    hand = "right" if s < 0 else "left"
    z = float(f["center"][2])
    if not 0.34 < z < 0.81 or f.get("projection", 0) < 0.028:
        raise ValueError("no low projecting bar")
    low = float(np.clip((0.81 - z) / 0.43, 0, 1))
    drop = 0.075 + 0.125 * low
    bend = 26 + 22 * low
    d = 0.36 + 0.035 * low
    m.approach(d, 0.135 * s)
    cuff = float(np.clip(f["height"] * 0.18, 0.018, 0.060))
    pitch = 15 + 12 * low
    twist = -s * 11
    blank = [0.04, 0.17, 0.05, 0.05, 0.05, 0.05]
    hook = [0.06, 0.28, 0.92, 0.97, 0.97, 0.92]
    lateral = 0.049 * s
    m.pose(
        "raise",
        1.21,
        hand,
        m.relative(-0.17, s * 0.13, cuff + 0.095),
        0,
        10,
        twist,
        bend * 0.61,
        0,
        blank,
        drop * 0.58,
    )
    m.pose("enter", 1.23, hand, m.relative(-0.052, s * 0.113, cuff), 0, pitch, twist, bend, 0, blank, drop)
    m.pose("engage", 0.85, hand, m.relative(-0.036, lateral, cuff), 0, pitch, twist, bend, 0, blank, drop)
    m.pose("hook", 1.74, hand, m.relative(-0.026, lateral, cuff), 0, pitch, twist, bend, 0, hook, drop)
    radius = float(np.clip(1.28 * f["height"], 0.26, 0.43))
    for name, theta in [("pull", 0.32), ("rotate", 0.69), ("swing", 1.06)]:
        x = -0.026 - radius * np.sin(theta)
        y = lateral - s * radius * (1 - np.cos(theta))
        m.pose(
            name,
            0.93,
            hand,
            m.relative(x, y, cuff),
            0,
            pitch,
            twist - s * theta * 27,
            bend * (1 - 0.36 * theta),
            -s * theta * 16,
            hook,
            drop * (1 - 0.33 * theta),
        )
    m.pose(
        "free",
        0.73,
        hand,
        m.relative(x, y, cuff),
        0,
        pitch,
        twist - s * theta * 27,
        bend * 0.62,
        -s * 17,
        blank,
        drop * 0.65,
    )
    m.pose("disengage", 1.45, hand, m.relative(-d - 0.03, s * 0.17, 0.14), 0, 44, 0, 4, 0, [0] * 6, 0.01)
    m.p.wait("open", 0.44)
    return m.p.finish()


def align_hook(cmd, i, odom, record):
    """Predict the open fingers' miss using only robot kinematics before touching the bar."""
    f = record["features"]
    u, v = hardware.frame(f["angle"])
    s = record["alternate"]["arm"]
    hand = 2 if s > 0 else 3
    hit = at(cmd, "engage")
    error = tip_residual(cmd, odom, f, ("enter", "engage")) + cmd.ref[hit, hand, :3] - cmd.ref[i, hand, :3]
    if not np.isfinite(error).all() or np.linalg.norm(error) > 0.19:
        return np.zeros(3)
    # Aim inside the visible projection, with the pads on the near side of the handle.
    dx = np.clip(f["projection"] * 0.71 - error @ u, -0.045, 0.067)
    dy = np.clip(s * 0.021 - error @ v, -0.044, 0.044)
    delta = dx * u + dy * v
    delta[2] = np.clip(-error[2], -0.025, 0.025)
    delta *= min(1.0, 0.071 / max(0.001, np.linalg.norm(delta)))
    tick = np.arange(i, len(cmd.ref))
    gain = smooth(np.clip((tick - i) / (hit - i), 0, 1)) * smooth(
        np.clip((at(cmd, "rotate") - tick) / (at(cmd, "rotate") - at(cmd, "hook")), 0, 1)
    )
    cmd.ref[i:, hand, :3] += gain[:, None] * delta
    cmd.check(12)
    return delta


def clear_object(cmd, f):
    """Increase clearance during traverse and move the shoulders toward the target before descending."""
    a, b, c, d = [at(cmd, name) for name in ("raise_free_hand", "cross_above", "lower", "slide")]
    travel = cmd.ref[c, 2:4, :3] - cmd.ref[d, 2:4, :3]
    hand = int(np.argmax(np.linalg.norm(travel, axis=1)))
    u = travel[hand].copy()
    u[2] = 0
    length = np.linalg.norm(u)
    if length < 0.07:
        raise ValueError("no clear sweep direction")
    u /= length
    t = np.arange(a, d + 1)
    approach = smooth(np.clip((t - a) / (b - a), 0, 1))
    remain = smooth(np.clip((d - t) / (d - c), 0, 1))
    # A wrist that barely reaches behind the item can hit it on approach.
    # Bring the upper body and wrist forward together, without moving either foot.
    reach = np.subtract(f["center"], cmd.ref[c, 0, :3]) @ u
    extra = float(np.clip(reach - 0.445, 0, 0.048))
    advance = extra * (approach * remain)[:, None] * u
    cmd.ref[a : d + 1, :2, :3] += advance[:, None, :]
    cmd.ref[a : d + 1, 2 + hand, :3] += advance
    rise = smooth(np.clip((t - a) / (0.57 * (b - a)), 0, 1))
    descend = smooth(np.clip((c - t) / (c - b), 0, 1))
    cmd.ref[a : d + 1, 2 + hand, 2] += np.clip(0.5 * f["height"], 0.042, 0.072) * rise * descend
    cmd.check(12)
    return cmd


def widen(previous, f, sign):
    """Approach a partially swung door from the free edge, press the inner face with the other hand."""
    u, v = hardware.frame(previous["angle"])
    delta = np.subtract(f["center"], previous["center"])
    moved = float(-delta @ u)
    across = float(-sign * (delta @ v))
    if not (
        sign in (-1, 1)
        and 0.135 <= moved <= 0.32
        and 0.012 <= across <= min(moved, 0.185)
        and abs(delta[2]) < 0.076
        and 0.34 < f["center"][2] < 0.78
    ):
        raise ValueError("no consistent partial swing across views")
    m = hardware.Motion(dict(f, angle=previous["angle"]))
    hand = "left" if sign < 0 else "right"
    depth = float(np.clip(moved * 0.62, 0.090, 0.145))
    low = float(np.clip((0.81 - f["center"][2]) / 0.43, 0, 1))
    drop = 0.089 + 0.138 * low
    bend = 28 + 22 * low
    # Stay outside the swept volume. The other hand goes around the free edge
    # before crossing toward the hinge, so the fingers never have to pull a grip.
    m.approach(0.315, -sign * 0.203)
    for name, sec, x, y, z, yaw, lean, turn in [
        ("raise", 1.32, -0.145, 0.165, 0.105, 4, 0.62, 0),
        ("outside", 1.18, 0.012, 0.162, 0.066, 0, 0.94, 0),
        ("enter", 1.10, depth - 0.038, 0.123, 0.048, 0, 1.0, 0),
        ("behind", 1.10, depth - 0.024, -0.032, 0.038, 26, 1.0, 12),
        ("push", 1.22, -0.045, -0.117, 0.035, 62, 0.91, 25),
        ("widen", 1.36, -0.197, -0.234, 0.05, 95, 0.74, 42),
        ("free", 0.97, -0.086, -0.108, 0.075, 52, 0.80, 23),
        ("disengage", 1.70, -0.305, 0.015, 0.115, 18, 0.21, 1),
    ]:
        m.pose(
            name,
            sec,
            hand,
            m.relative(x, sign * y, z),
            0,
            18 + 10 * low,
            -sign * yaw,
            bend * lean,
            -sign * turn,
            [0.02, 0.26, 0.13, 0.13, 0.13, 0.13],
            drop * lean,
        )
    m.p.pose("clear", 1.1, body=[0, 0, 0, 0, 0], **{hand: "rest", hand + "_hand": [0] * 6})
    m.p.wait("open", 0.55)
    return m.p.finish(), moved, across
