"""Recheck the moving edges and the item's appearance before a local correction."""

from types import SimpleNamespace

import cv2
import numpy as np

from s2b.curves import smooth
from s2b.experience.coupling import at
from s2b.experience.hardware import frame
from s2b.locoman.motion import linpose
from s2b.onboard.evidence import Evidence
from s2b.onboard.vision import bearing, project
from s2b.subgoal.motion import dwell


def front_position(rgb, lens, odom, grip):
    """Independent displacement cue. Two visible parallel bars alone may be the handle."""
    o, a = odom.camera(lens)
    view = SimpleNamespace(view=lambda _: (rgb[:, :, ::-1], o, a), K=lens.K)
    c = np.array(grip["center"], float)
    c[2] = grip["support"]
    u, v = frame(grip["angle"])
    edge = Evidence.rail(view, "", c, u, v, max(0.19, 1.85 * grip["width"]), -0.44, 0.10)
    return None if edge is None else -edge


def signature(rgb, box):
    """Hue mode of a compact, chromatic foreground. No fixed colour or object name."""
    x, y, r, t = np.rint(box).astype(int)
    if x < 0 or y < 0 or r > rgb.shape[1] or t > len(rgb) or min(r - x, t - y) < 5:
        return None
    patch = cv2.cvtColor(rgb[y:t, x:r], cv2.COLOR_RGB2HSV).astype(int)
    h, s, v = patch.transpose(2, 0, 1)
    valid = (s > 96) & (v > 55)
    if valid.sum() < max(12, 0.12 * h.size):
        return None
    hist = np.bincount(h[valid], minlength=180)
    peak = np.argmax(sum(np.roll(hist, d) for d in range(-5, 6)))
    selected = valid & (abs((h - peak + 90) % 180 - 90) < 10)
    if selected.sum() < max(0.10 * h.size, 0.52 * valid.sum()):
        return None
    return int(peak), float(np.median(s[selected])), float(np.median(v[selected]))


def localize(sig, rgb, lens, odom, item):
    """Find a unique patch matching the old object at its estimated mid-height."""
    if sig is None:
        return None
    o, a = odom.camera(lens)
    c = np.array(item["center"], float)
    uv = project(c, lens.K, o, a)
    hue, sat, val = sig
    h, s, v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16).transpose(2, 0, 1)
    selected = (abs((h - hue + 90) % 180 - 90) < 11) & (s > max(76, 0.56 * sat)) & (v > max(35, 0.39 * val))
    mask = cv2.morphologyEx(selected.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask, 8)
    depth = float((c - o) @ a[:, 2])
    if depth <= 0.15 or o[2] < c[2] + 0.10:
        return None
    width = lens.K[0, 0] * item["width"] / depth
    found = []
    for j in range(1, n):
        x, y, w, t, count = stats[j]
        if (
            count < max(20, 0.12 * width**2)
            or x < 2
            or y < 2
            or x + w > rgb.shape[1] - 2
            or y + t > len(rgb) - 2
            or not 0.47 * width < w < 1.82 * width
            or not 0.45 * width < t < 3.1 * width
        ):
            continue
        ray = bearing(centres[j], lens.K, a)[0]
        if ray[2] > -0.13:
            continue
        xyz = o + ray * ((c[2] - o[2]) / ray[2])
        if (
            np.linalg.norm(xyz - c) < min(0.22, 3.6 * item["width"])
            and np.linalg.norm(centres[j] - uv) < 2.6 * width
        ):
            found.append(xyz)
    return found[0] if len(found) == 1 else None


def leave_clearance(cmd, i, f):
    """Use the guarded sweep for an opening verified after the initial pull."""
    from copy import deepcopy

    from s2b.replan.techniques import clear_object

    a, b, c = (at(cmd, x) for x in ("raise_free_hand", "cross_above", "lower"))
    if (
        i >= a
        or not i < a < b < c
        or not np.allclose(cmd.ref[a : c + 1, 4:, :3], cmd.ref[i, 4:, :3], atol=0.001)
    ):
        return None
    candidate = clear_object(deepcopy(cmd), f)
    delta = candidate.ref - cmd.ref
    if np.any(delta[: i + 1]) or np.any(delta[:, 4:]) or not np.isfinite(delta).all():
        raise ValueError("invalid sweep transition")
    cmd.ref[i + 1 :] = candidate.ref[i + 1 :]
    return {
        "event": "sweep_clearance",
        "tick": i,
        "entry": a,
        "end": c,
        "rise_m": float(delta[b, 2:4, 2].max()),
    }


def sweep_target(cmd, i, obs, f):
    """Refresh transverse aim from several views before the descent can hit a standing item."""
    if i != at(cmd, "cross_above") or len(obs) < 2:
        return None
    points = [p for p in obs if p is not None]
    r = 0.5 * f["width"]
    if len(points) < 2 or np.linalg.norm(points[-1] - points[-2]) > 0.72 * r:
        return None
    center = np.mean(points[-2:], axis=0)
    _u, v = frame(f["angle"])
    inc = center - np.array(f["center"])
    if np.linalg.norm(inc) > 1.85 * r or abs(inc @ v) < 0.18 * r:
        return None
    # A colour centroid on the visible face is biased towards the camera.
    # Stop it from shortening the approach. Correct only across the sweep.
    side = float(np.clip(inc @ v, -r, r))
    f["center"] = (np.array(f["center"]) + side * v).tolist()
    return {"tick": i, "event": "sweep_remeasure", "lateral_m": side}


def sweep_residual(cmd, i, odom, f, initial):
    """Compensate a saturated lateral trim while the fingertip bundle is still above the object."""
    from s2b.subgoal.motion import tip_residual

    a, b, d = (at(cmd, key) for key in ("lower", "slide", "release"))
    if i != at(cmd, "cross_above") or a - i < 25:
        return None
    u, v = frame(f["angle"])
    err = tip_residual(cmd, odom, f, ("lower", "slide"))
    r = f["width"] / 2
    remaining = (err + initial) @ v
    if (
        not np.isfinite(err).all()
        or err[2] < 0.54 * f["height"]
        or err @ u < 1.5 * r
        or not r < abs(remaining) < 3.5 * r
        or abs(initial @ v) < 0.076
    ):
        return None
    hand = int(np.argmax(np.linalg.norm(cmd.ref[a, 2:4, :3] - cmd.ref[b, 2:4, :3], axis=1)))
    shift = -v * np.clip(remaining, -min(0.048, 1.5 * r), min(0.048, 1.5 * r))
    t = np.arange(i, len(cmd.ref))
    weight = smooth((t - i) / max(24, a - i - 14)) * smooth((d - t) / (d - b))
    cmd.ref[i:, 2 + hand, :3] += weight[:, None] * shift
    cmd.check(12)
    return {"event": "sweep_trim", "tick": i, "shift": shift.tolist(), "predicted_side_m": float(remaining)}


def correct_pass(cmd, i, f, error, location):
    """Change the hand path around a reobserved source, leaving both feet stationary."""
    a, b, c, d, e = [at(cmd, k) for k in ("raise_free_hand", "cross_above", "lower", "slide", "release")]
    if i < e or not np.allclose(cmd.ref[a : e + 1, 4:, :3], cmd.ref[i, 4:, :3], atol=0.0005):
        raise ValueError("no stationary return path")
    move = cmd.ref[c, 2:4, :3] - cmd.ref[d, 2:4, :3]
    arm = int(np.argmax(np.linalg.norm(move, axis=1)))
    u = move[arm].copy()
    u[2] = 0
    u /= max(0.01, np.linalg.norm(u))
    v = np.r_[-u[1], u[0], 0.0]
    r = 0.5 * f["width"]
    aim = location - np.array(f["center"]) - error
    # The fingers need room beyond the far face when lowering, and should cross
    # the centreline below mid-height instead of brushing the near side from above.
    delta = v * np.clip(aim @ v, -2.1 * r, 2.1 * r) + u * np.clip(aim @ u + 1.85 * r, -0.016, 0.073)
    delta[2] = np.clip(-0.30 * f["height"] - error[2], -0.032, 0.015)
    if not 0.012 < np.linalg.norm(delta) < 0.112:
        raise ValueError("no supported change to approach")
    lead = 78
    tail = dwell(cmd, i, lead + e - a + 22)
    pre = linpose(cmd.ref[i], cmd.ref[a], smooth(np.linspace(0, 1, lead + 1)))
    tail.ref[: lead + 1] = pre
    tail.ref[lead + 1 : lead + 1 + e - a] = cmd.ref[a + 1 : e + 1]
    tail.ref[lead + 1 + e - a :] = cmd.ref[e]
    tail.ref[:, 4:] = cmd.ref[i, 4:]
    tail.ref[0] = cmd.ref[i]
    t = np.arange(len(tail.ref)) - lead + a
    w = smooth((t - a) / (b - a)) * smooth((e - t) / (e - d))
    tail.ref[:, arm + 2, :3] += w[:, None] * delta
    tail.phases = {"second_pass": [0, (len(tail.ref) - 1) / 50]}
    tail.check(12)
    return tail, delta


def hook_adjustment(cmd, i, grip, error):
    """Treat collision with the top as a censored measurement of tip height.

    A finger resting on the upper face did not track the commanded height. Compensating
    for its full vertical and horizontal residual can send it below and in front of the bar.
    Use a smaller approach change and remove it on clearance.
    """
    a, b, c, d = [at(cmd, key) for key in ("above_grip", "engage", "draw", "clear_grip")]
    if i < d or not np.allclose(cmd.ref[a : d + 1, 4:, :3], cmd.ref[i, 4:, :3], atol=0.001):
        raise ValueError("no stationary return to handle")
    if np.linalg.norm(error) > 0.21 or not np.isfinite(error).all():
        raise ValueError("contact out of correction range")
    arm = 2 + int(np.argmax(np.linalg.norm(cmd.ref[b, 2:4, :3] - cmd.ref[c, 2:4, :3], axis=1)))
    u, v = frame(grip["angle"])
    top = error[2] > 0.5 * grip["height"]
    along = np.clip(-0.33 * (error @ u) if top else 0.016 - 0.72 * (error @ u), -0.038, 0.036)
    side = np.clip(-error @ v, -0.55 * grip["width"], 0.55 * grip["width"])
    rise = np.clip(-0.24 * grip["height"] if top else -0.55 * error[2], -0.033, 0.027)
    offset = along * u + side * v + [0, 0, rise]
    if np.linalg.norm(offset) < 0.007:
        raise ValueError("no distinct correction")
    lead = 80
    t = np.arange(lead + d - a + 1)
    w = smooth(t / (lead + b - a)) * smooth((len(t) - 1 - t) / max(d - c, 1))
    tail = dwell(cmd, i, len(t) - 1)
    tail.ref[: lead + 1] = linpose(cmd.ref[i], cmd.ref[a], smooth(t[: lead + 1] / lead))
    tail.ref[lead + 1 :] = cmd.ref[a + 1 : d + 1]
    tail.ref[:, 4:] = cmd.ref[i, 4:]
    tail.ref[:, arm, :3] += w[:, None] * offset
    tail.ref[0] = tail.ref[-1] = cmd.ref[i]
    tail.check(12)
    return tail, offset
