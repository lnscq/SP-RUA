"""Sensor-gated proposals and prefix-preserving edits to existing Sparse5/O6 commands."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from s2b.curves import smooth
from s2b.experience import contour, policy, workpieces
from s2b.experience.coupling import at
from s2b.experience.measure import FAILURES
from s2b.locoman.motion import linpose
from s2b.onboard.vision import View, project
from s2b.sim import Command


def visible_drop(packet, moves, bank, memory, *, after_access=False):
    """Expose the acquisition skill independently of a longer demonstration."""
    if (
        not moves
        or moves[0].get("action") != "carry"
        or not moves[0].get("goal")
        or not moves[0].get("box")
    ):
        return None
    first = moves[0]
    try:
        f = workpieces.compact(View(packet), "into", {}, [first])
        shift = np.subtract(f["goal"], f["center"])
        if not (
            0.023 <= f["width"] <= (0.105 if after_access else 0.095)
            and 0.055 <= f["height"] <= 0.28
            and f["score"] >= 0.60
            and f["support"] > 0.35
            and 0.13 < np.linalg.norm(shift[:2]) < (0.91 if after_access else 0.56)
            and abs(f["goal"][2] - f["support"]) < 0.20
        ):
            return None
        record = {
            "route": "contact",
            "program": "pinch",
            "features": f,
            "lessons": policy.library(bank)["pinch"]["lessons"],
        }
        return policy.compile_program(record, bank, memory), record
    except FAILURES:
        return None


def observe(f, odom, lens, rgb, radius=0.125):
    """Search beyond the original local servo radius using only camera edges and odometry."""
    o, a = odom.camera(lens)
    try:
        fit = contour.object_fit(f, rgb, lens.K, o, a, radius)
        ratios = [fit[q] / f[q] for q in ("width", "height")]
        if (
            min(ratios) >= 0.74
            and max(ratios) <= 1.28
            and fit["score"] >= 0.62
            and np.isfinite(fit["center"]).all()
        ):
            return fit
    except FAILURES:
        pass
    return None


def displacement(f, before, now):
    """No movement on a single ambiguous match, inconsistent scale or an unreachable jump."""
    evidence = {"consistent": False}
    if not before or not now:
        return evidence, None
    agree = float(np.linalg.norm(np.subtract(before["center"], now["center"])))
    confidence = float(min(before["score"], now["score"]))
    evidence.update(disagreement_mm=round(1000 * agree), min_contour_quality=round(confidence, 3))
    if not (agree <= 0.021 and confidence >= 0.68):
        return evidence, None
    shift = 0.4 * np.array(before["center"]) + 0.6 * np.array(now["center"]) - np.asarray(f["center"])
    shift[2] = 0.0
    distance = np.linalg.norm(shift)
    evidence.update(
        consistent=True,
        horizontal_shift_mm=round(1000 * distance),
        width_mm=round(f["width"] * 1000),
    )
    if not max(0.032, 0.64 * f["width"]) < distance <= 0.116:
        return evidence, None
    return evidence, shift


def source_conflict(f, first, second, hand):
    """A confident stationary outline away from the gripper contradicts a successful pickup."""
    evidence, _ = displacement(f, first, second)
    if not evidence["consistent"]:
        return False
    width = f["width"]
    height = f["height"]
    source = np.mean([first["center"], second["center"]], axis=0)
    separation = np.subtract(hand, source)
    still = evidence["horizontal_shift_mm"] <= 1000 * min(0.045, 0.55 * width)
    clear = np.linalg.norm(separation[:2]) > width or separation[2] > height
    return bool(still and clear and evidence["min_contour_quality"] >= 0.70)


def reaim(runner, i, delta, fit):
    """Move only the grasping wrist. Remove this offset completely by transport."""
    ctrl = runner.policy
    cmd = runner.cmd
    if not np.isfinite(delta).all() or np.linalg.norm(delta) > 0.116 or i >= at(cmd, "outside"):
        raise ValueError("out of range re-aim")
    ctrl.shift(cmd, i, at(cmd, "outside"), delta)
    ctrl.target = ctrl.target + delta
    ctrl.f = dict(ctrl.f, center=ctrl.target.tolist())
    ctrl.first = fit
    runner.changes.append(
        {
            "tick": i,
            "event": "reaim",
            "hand": ctrl.h,
            "shift": delta.tolist(),
            "target": ctrl.target.tolist(),
        }
    )
    cmd.check(12)


def stop(cmd, i):
    cmd.ref = cmd.ref[: i + 1]
    cmd.fingers = cmd.fingers[: i + 1]
    cmd.hold = cmd.hold[: i + 1]
    cmd.phases = {name: [a, min(b, i / 50)] for name, (a, b) in cmd.phases.items() if round(a * 50) < i}
    cmd.phases["hold"] = [i / 50, i / 50]
    cmd.check(12)


def stable(cmd, i):
    return (
        i > 10
        and cmd.ref[i, 4:, 2].max() < 0.095
        and np.max(np.abs(cmd.ref[i, 4:, :3] - cmd.ref[i - 6, 4:, :3])) < 0.008
    )


def insert(cmd, i, segment, name):
    """Insert a closed excursion between two ticks. All pre-existing targets through i are immutable."""
    if not stable(cmd, i):
        raise ValueError("no double support")
    n = len(segment.ref) - 1
    for a in ("ref", "fingers", "hold"):
        poses = getattr(cmd, a)
        extra = getattr(segment, a)
        if not np.allclose(extra[[0, -1]], poses[i], atol=1e-8, rtol=0):
            raise ValueError("disconnected excursion")
    for a in ("ref", "fingers", "hold"):
        poses = getattr(cmd, a)
        setattr(
            cmd,
            a,
            np.concatenate([poses[: i + 1], getattr(segment, a)[1:], poses[i + 1 :]]),
        )
    cmd.phases = {
        k: [
            (round(a * 50) + n * (round(a * 50) >= i)) / 50,
            (round(b * 50) + n * (round(b * 50) > i)) / 50,
        ]
        for k, (a, b) in cmd.phases.items()
    }
    cmd.phases[name] = [i / 50, (i + n) / 50]
    cmd.check(12)
    return n


def dwell(cmd, i, n=15):
    return Command(*(np.repeat(a[i : i + 1], n + 1, axis=0) for a in (cmd.ref, cmd.fingers, cmd.hold)))


def tip_residual(cmd, odom, f, phases=("engage", "draw")):
    """Estimate the finger bundle relative to a horizontal grip using only O6 FK."""
    b, c = (at(cmd, key) for key in phases)
    h = int(np.argmax(np.linalg.norm(cmd.ref[b, 2:4, :3] - cmd.ref[c, 2:4, :3], axis=1)))
    tips = []
    for digit in ("index", "middle", "ring", "pinky"):
        body = odom.fk.body(("lh" if h == 0 else "rh") + "_" + digit + "_distal")
        tips.append(odom.pos + body.xpos + body.xmat.reshape(3, 3) @ [0.013, 0.0, 0.036])
    return np.mean(tips, axis=0) - np.asarray(f["center"])


def center_pass(cmd, i, odom, f):
    """Align the approaching finger bundle across the predicted push line."""
    if i != at(cmd, "cross_above"):
        raise ValueError("correct before entering the contact")
    a, b = at(cmd, "lower"), at(cmd, "slide")
    move = cmd.ref[a, 2:4, :3] - cmd.ref[b, 2:4, :3]
    h = int(np.argmax(np.linalg.norm(move, axis=1)))
    normal = np.r_[-move[h, 1], move[h, 0], 0.0]
    if np.linalg.norm(normal) < 0.07:
        return np.zeros(3)
    normal /= np.linalg.norm(normal)
    error = tip_residual(cmd, odom, f, ("lower", "slide"))
    # Do not follow a spurious measurement or switch arms in flight.
    if np.linalg.norm(error) > 0.34 or abs(normal @ error) > 0.15:
        return np.zeros(3)
    delta = -np.clip(normal @ error, -0.09, 0.09) * normal
    descent = cmd.ref[a, h + 2, 2] - cmd.ref[i, h + 2, 2]
    clearance = error[2] + descent + 0.2 * f["height"]
    delta[2] = np.clip(-clearance, -0.015, 0.032)
    k = np.arange(i, len(cmd.ref))
    gain = smooth(np.clip((k - i) / max(1, a - i - 10), 0, 1)) * smooth(
        np.clip((at(cmd, "release") - k) / max(1, at(cmd, "release") - b), 0, 1)
    )
    cmd.ref[i:, 2 + h, :3] += gain[:, None] * delta
    cmd.check(12)
    return delta


def repull(cmd, i, f, error):
    """Approach a missed sliding grip from above. Change the hook depth and lateral aim, once."""
    a, b, c, d = [at(cmd, key) for key in ("above_grip", "engage", "draw", "clear_grip")]
    if i < d:
        raise ValueError("grip not clear")
    # Keep the stance fixed. Start from the current cleared posture instead of
    # replaying navigation or returning through a potentially obstructed path.
    arm = 2 + int(np.argmax(np.linalg.norm(cmd.ref[b, 2:4, :3] - cmd.ref[c, 2:4, :3], axis=1)))
    approach = cmd.ref[a].copy()
    approach[4:] = cmd.ref[i, 4:]
    ease = smooth(np.linspace(0.0, 1.0, 81))
    pre = linpose(cmd.ref[i], approach, ease)
    poses = np.concatenate([pre, cmd.ref[a + 1 : d + 1].copy()])
    poses[:, 4:] = cmd.ref[i, 4:]
    poses[0] = poses[-1] = cmd.ref[i]
    t = np.arange(len(poses))
    u = np.r_[np.cos(f["angle"]), np.sin(f["angle"]), 0.0]
    v = np.r_[-u[1], u[0], 0.0]
    # A high, blocked fingertip is often riding the leading edge of a support.
    # Approach from the free side and lower into the measured handle gap.
    blocked = error[2] > 0.35 * f["height"]
    # For a vertical miss, centre the finger pads over the grip. A low
    # lateral miss requires a small inward bias to reach behind the rim.
    along = np.clip((0.0 if blocked else 0.015) - error @ u, -0.075, 0.037)
    side = np.clip(-error @ v, -0.048, 0.048)
    z = np.clip(0.5 * (error[2] + 0.012), 0.015, 0.058)
    shift = along * u + side * v - [0.0, 0.0, z]
    w = smooth(np.clip(t / (80 + b - a), 0.0, 1.0)) * smooth(
        np.clip((len(t) - 1 - t) / max(d - c, 1), 0.0, 1.0)
    )
    poses[:, arm, :3] += w[:, None] * shift
    segment = dwell(cmd, i, len(t) - 1)
    segment.ref = poses
    segment.check(12)
    return segment, shift


def sweep_tail(record, cmd, i, delta, bank, memory):
    other = deepcopy(record)
    f = other["features"][1]
    f["center"] = (np.array(f["center"]) + delta).tolist()
    new = policy.compile_program(other, bank, memory).cmd
    start = at(new, "clear_grip")
    if len(cmd.ref) - i != len(new.ref) - start or not np.allclose(
        cmd.ref[i], new.ref[start], atol=1e-8, rtol=0
    ):
        raise ValueError("different stance or hand assignment")
    for field in ("ref", "fingers", "hold"):
        getattr(cmd, field)[i + 1 :] = getattr(new, field)[start + 1 :]
    cmd.check(12)
    return other


def resweep(cmd, i, f, error):
    """A second pass from above after two fresh views still show an upright object at the source."""
    a = at(cmd, "raise_free_hand")
    b = at(cmd, "cross_above")
    c = at(cmd, "lower")
    d = at(cmd, "slide")
    if i <= d or not stable(cmd, i):
        raise ValueError("arm not yet clear")
    direction = cmd.ref[c, 2:4, :3] - cmd.ref[d, 2:4, :3]
    h = int(np.argmax(np.linalg.norm(direction, axis=1)))
    lateral = np.r_[-direction[h, 1], direction[h, 0], 0.0]
    lateral /= max(0.01, np.linalg.norm(lateral))
    delta = -np.clip(error @ lateral, -f["width"], f["width"]) * lateral
    delta[2] = np.clip(-0.3 * f["height"] - error[2], -0.022, 0.018)
    if np.linalg.norm(delta) < 0.012:
        raise ValueError("no distinct approach justified")
    entry = linpose(cmd.ref[i], cmd.ref[a], smooth(np.linspace(0.0, 1.0, 66)))
    poses = np.concatenate([entry, cmd.ref[a + 1 : i + 1]])
    t = np.arange(len(poses))
    t0 = 65 + b - a
    w = smooth(np.clip(t / t0, 0, 1)) * smooth(np.clip((len(t) - 1 - t) / (i - d), 0, 1))
    poses[:, h + 2, :3] += delta * w[:, None]
    poses[:, 4:] = cmd.ref[i, 4:]
    poses[0] = poses[-1] = cmd.ref[i]
    segment = dwell(cmd, i, len(poses) - 1)
    segment.ref = poses
    segment.check(12)
    return segment, delta


def lateral_trim(cmd, i, odom, f):
    """Use measured tool tracking error a second time, outside the object's near surface."""
    a, b = at(cmd, "lower"), at(cmd, "slide")
    sweep = cmd.ref[a, 2:4, :3] - cmd.ref[b, 2:4, :3]
    h = int(np.argmax(np.linalg.norm(sweep, axis=1)))
    along = sweep[h].copy()
    along[2] = 0.0
    along /= max(0.01, np.linalg.norm(along))
    side = np.r_[-along[1], along[0], 0.0]
    error = tip_residual(cmd, odom, f, ("lower", "slide"))
    r = f["width"] / 2.0
    # Stop lateral motion once the fingertips could already be in contact.
    if not (1.5 * r < error @ along < 0.24 and abs(error @ side) < 3 * r):
        return np.zeros(3)
    delta = -side * np.clip(0.75 * (error @ side), -0.55 * r, 0.55 * r)
    t = np.arange(i, len(cmd.ref))
    weight = smooth(np.clip((t - i) / max(1, a - i), 0.0, 1.0)) * smooth(
        np.clip((at(cmd, "release") - t) / max(1, at(cmd, "release") - b), 0.0, 1.0)
    )
    cmd.ref[i:, 2 + h, :3] += weight[:, None] * delta
    cmd.check(12)
    return delta


def reframe(cmd, i, f, odom, lens, rgb):
    """Return the camera to the double-support view where the source was unobscured."""
    j = at(cmd, "clear_grip")
    if not stable(cmd, i) or not np.allclose(cmd.ref[i, 4:], cmd.ref[j, 4:], atol=0.001):
        raise ValueError("cannot observe again from this stance")
    if i != len(cmd.ref) - 1:
        raise ValueError("observe only after clearance")
    t = smooth(np.linspace(0.0, 1.0, 91))
    target = cmd.ref[j].copy()
    # Re-centre a high or clipped source in the field of view. Limit extra torso pitch.
    camera = odom.camera(lens)
    uv = project(np.array(f["center"]), lens.K, *camera)
    adjust = np.clip(np.arctan2(uv[1] - rgb.shape[0] * 0.5, lens.K[1, 1]), -0.27, 0.19)
    rotation = Rotation.from_quat(target[1, 3:], scalar_first=True)
    target[1, 3:] = (rotation * Rotation.from_rotvec([0.0, adjust, 0.0])).as_quat(scalar_first=True)
    poses = linpose(cmd.ref[i], target, t)[1:]
    # Arc the wrists clear instead of going straight through the opening.
    poses[:, 2:4, 2] += (0.08 * np.sin(np.pi * t[1:]) ** 2)[:, None]
    fingers = cmd.fingers[i] + (cmd.fingers[j] - cmd.fingers[i]) * t[1:, None]
    cmd.ref = np.concatenate([cmd.ref, poses])
    cmd.fingers = np.concatenate([cmd.fingers, fingers])
    cmd.hold = np.r_[cmd.hold, np.zeros(len(poses))]
    cmd.phases["inspect_source"] = [i / 50, (i + len(poses)) / 50]
    cmd.check(12)
    return len(poses)
