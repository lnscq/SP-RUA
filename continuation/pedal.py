"""Recover a low actuator from several projected floor views and walk a loaded grip to it."""

import cv2
import numpy as np
from PIL import Image

from s2b.experience.hardware import frame
from s2b.locoman.motion import wrap
from s2b.model import DT
from s2b.onboard.reflect import read
from s2b.onboard.vision import project

from . import bridge, receiver


def floor_patch(rgb, K, origin, axes, face):
    """Return metric samples on a shallow plane around the estimated bottom edge."""
    front, lat = frame(face["angle"])
    edge = np.array(face["center"]) - 0.5 * face["depth"] * front
    edge[2] = 0.035
    y = np.arange(-0.18, 0.182, 0.002)
    x = np.arange(-0.10, 0.162, 0.002)
    xyz = edge - x[:, None, None] * front - y[None, :, None] * lat
    rays = project(xyz, K, origin, axes)
    if np.min((xyz - origin) @ axes[:, 2]) < 0.15 or np.ptp(rays[..., 0]) < 28 or np.ptp(rays[..., 1]) < 22:
        raise ValueError("insufficient image resolution at the base")
    if np.any(rays < 1) or np.any(rays >= np.array(rgb.shape[:2][::-1]) - 2):
        raise ValueError("clipped actuator search region")
    return cv2.remap(rgb, rays.astype("float32"), None, cv2.INTER_LINEAR), x, y


def extension(tile, x, y):
    """Fit three sides of a short projection. Compare both flanks with the floor, independent of hue."""
    colors = cv2.GaussianBlur(tile, (5, 5), 1.7).astype(float)
    # Compare the two sides and the centre with a point closer to the robot.
    # A single transverse stripe or the front edge alone will fail this check.
    centers = np.arange(-0.04, 0.041, 0.008)
    widths = np.arange(0.068, 0.192, 0.012)
    front = np.arange(0.022, 0.132, 0.006)
    c, w, f = np.stack(np.meshgrid(centers, widths, front, indexing="ij"), axis=-1).reshape(-1, 3).T

    def sample(xy, offset):
        ii = np.rint((xy - x[0]) / 0.002).astype(int)
        jj = np.rint((offset - y[0]) / 0.002).astype(int)
        return colors[ii, jj]

    def change(a, b):
        return np.linalg.norm(a - b, axis=-1) / np.sqrt(3)

    ref = f - np.minimum(0.030, f * 0.59)
    outside = f + 0.019
    center = sample(ref, c)
    across = []
    sides = []
    for s in (-1, 1):
        outer = sample(ref, c + s * (w * 0.5 + 0.024))
        inner = sample(ref, c + s * (w * 0.5 - 0.018))
        sides.append(change(inner, outer) - 0.28 * change(center, inner))
        across.append(change(sample(f - 0.014, c + s * w * 0.19), sample(outside, c + s * w * 0.19)))
    fore = np.minimum(*across)
    side = np.minimum(*sides)
    score = (
        np.minimum(fore, side)
        + 0.35 * (fore + side)
        - 0.5 * change(center, sample(f - 0.012, c))
        - np.abs(c) * 250
    )
    best = np.argmax(score)
    if min(fore[best], side[best]) < 28 or score[best] < 48:
        raise ValueError("no three-sided protrusion")
    return np.array([f[best], c[best], w[best], score[best]])


def find(packet, face):
    if not (
        0.12 < face["depth"] < 0.52 and 0.13 < face["width"] < 0.58 and 0.25 < face["center"][2] < 0.83
    ):
        raise ValueError("unverified receiver outline")
    rec = read(packet / "observation.json")
    matches = []
    for row in rec["frames"]:
        rgb = np.array(Image.open(packet / row["image"]).convert("RGB"))
        try:
            tile, x, y = floor_patch(
                rgb, np.array(rec["intrinsic"]), np.array(row["origin"]), np.array(row["axes"]), face
            )
            matches.append(extension(tile, x, y))
        except ValueError:
            continue
    if len(matches) < 2:
        raise ValueError("no repeatable floor contact")
    d = np.asarray(matches)
    center = np.median(d, axis=0)
    valid = (np.abs(d[:, :3] - center[:3]) < [0.022, 0.022, 0.046]).all(axis=1)
    if valid.sum() < 2:
        raise ValueError("inconsistent pad position")
    depth, transverse, width, score = np.median(d[valid], axis=0)
    if width > face["width"] * 0.88 or abs(transverse) > 0.25 * face["width"]:
        raise ValueError("pad and receiver axes disagree")
    u, v = frame(face["angle"])
    c = np.asarray(face["center"]) - (face["depth"] / 2 + depth * 0.50) * u - transverse * v
    c[2] = 0.0
    return {
        "center": c.tolist(),
        "angle": face["angle"],
        "depth": float(depth),
        "width": float(width),
        "contrast": float(score),
        "views": int(valid.sum()),
    }


def step(cmd, i, odom, scan_frame, pad, load, k, horizon):
    actual = bridge.require_support(cmd, i, odom)
    p = receiver.loaded_path(cmd, i)
    anchor = bridge.Frame.stance(cmd.ref[i], p.base)
    point = scan_frame.world(pad["center"])
    c = anchor.world(actual.local(point))
    yaw = float(wrap(scan_frame.yaw + pad["angle"] - actual.yaw)) + anchor.yaw
    if abs(wrap(yaw - anchor.yaw)) > 0.66:
        raise ValueError("pedal outside forward corridor")
    u, v = frame(yaw)
    side = load.s
    # Keep the occupied hand beside the load and choose the foot on the same side.
    toe = 0.091 + k.get("margin", 0.03) - k.get("compensate", 0.0)
    end = c - toe * u - side * k.get("lane", 0.10) * v
    span = np.linalg.norm(end[:2] - p.xy)
    if not 0.15 < span < 0.93:
        raise ValueError("unsafe step length")
    steps = max(3, int(np.ceil(max(span / k.get("step", 0.125), abs(wrap(yaw - p.yaw)) / 0.23))) + 1)
    lead = side if (steps - 2) % 2 == 0 else -side
    p.walk(
        "approach_pad",
        [*end[:2], np.degrees(yaw)],
        steps=steps,
        period=0.55,
        rise=0.065,
        lead="left" if lead > 0 else "right",
        tau=k.get("tau", 0.25),
        arms="fixed",
    )
    press = end + side * 0.10 * v + k.get("advance", 0.039) * u
    press[2] = p.base[4, 2] + k.get("contact", 0.003)
    foot = "left_foot" if side > 0 else "right_foot"
    p.pose(
        "depress",
        0.82,
        body=[0.018, 0.023 * side, 0.021, 13, 0],
        **{foot: [*press, 0.0, k.get("push", 8.0), np.degrees(yaw)]},
    )
    p.wait("stabilize", 0.86)
    p.pose("check_mouth", 0.58, body=[0, 0.018 * side, 0.018, 24, 0])
    p.wait("look_inside", 0.40)
    tail = p.finish()
    if not np.array_equal(tail.fingers, np.broadcast_to(cmd.fingers[i], tail.fingers.shape)):
        raise ValueError("changed load command")
    if horizon - i - len(tail.ref) < 160:
        raise ValueError("insufficient time to verify and place")
    full = bridge.attach(cmd, i, tail, horizon, "turn")
    return full, {"steps": steps, "foot": foot, "walk_m": float(span), "seconds": round(p.ticks * DT, 2)}


def evidence(info):
    """The agent only needs the footprint confidence and a precompiled option."""
    data = {k: v for k, v in info.items() if k in ("hand", "rejected", "motion")}
    if "floor_projection" in info:
        fit = info["floor_projection"]
        data["matched_views"] = fit["views"]
        data["pad_width_mm"] = round(fit["width"] * 1000)
    return data


def correction_clock(cmd, start, surveyed, pad, load):
    from s2b.experience.coupling import at

    foot = 4 + load.h
    end = at(cmd, "approach_pad")
    z = cmd.ref[start:end, foot, 2]
    swing = np.flatnonzero(z - z[0] > 0.001)
    if not len(swing):
        return None
    takeoff = int(swing[np.r_[0, np.flatnonzero(np.diff(swing) > 1) + 1][-1]]) + start
    return takeoff - 4, surveyed.world(pad["center"]), foot


def remeasure(rgb, lens, odom, face):
    """Fit the projection again just before swinging, without changing the old survey."""
    try:
        tile, x, y = floor_patch(rgb, lens.K, *odom.camera(lens), face)
        return extension(tile, x, y)[:3]
    except ValueError:
        return None


def toe_target(face, pad, samples):
    """Allow the front of the sole to overhang the visible edge of the pad."""
    rows = np.asarray([v for v in samples if v is not None])
    if len(rows) < 2 or not np.isfinite(rows).all():
        return None
    med = np.median(rows, axis=0)
    valid = np.all(np.abs(rows - med) < [0.016, 0.017, 0.048], axis=1)
    if valid.sum() < 2:
        return None
    distance, across, width = np.median(rows[valid], axis=0)
    u, v = frame(face["angle"])
    center = np.asarray(pad["center"])
    edge = np.asarray(face["center"]) - u * (0.5 * face["depth"] + distance) - v * across
    edge[2] = 0.0
    change = (edge - center) @ u + 0.5 * pad["depth"]
    if abs(change) > 0.046 or abs((edge - center) @ v) > 0.039 or abs(width - pad["width"]) > 0.067:
        return None
    # Correct the apparent shift of the edge; retain half the original
    # protrusion rather than pushing the toe against the vertical face.
    overlap = 0.5 * pad["depth"]
    advance = np.clip(change, 0, 0.036)
    if advance < 0.008:
        return None
    return center + u * advance, {
        "edge_change_m": float(change),
        "overlap_m": float(overlap),
        "views": int(valid.sum()),
    }


def witness_clock(cmd, i, foot):
    """Look on either side of touchdown and again when the other foot lands."""
    from s2b.experience.coupling import at

    end = at(cmd, "approach_pad")
    times = set()
    for j in (foot, 9 - foot):
        swing = np.flatnonzero(cmd.ref[i:end, j, 2] - cmd.ref[i, j, 2] > 0.001)
        if len(swing):
            times.update(i + int(swing[-1]) + off for off in (-6, 0, 4, 8, 12, 16))
    return {t for t in times if i < t < end}


def align(cmd, i, odom, goal, foot):
    """Update the final swing from measured sole positions, never dragging a planted foot."""
    from s2b.curves import rot, smooth
    from s2b.experience.coupling import at

    end = at(cmd, "approach_pad")
    lift = cmd.ref[i:end, 4:, 2] - cmd.ref[i, 4:, 2]
    if np.max(odom.poses[4:, 2]) > 0.086 or not np.isfinite(odom.poses).all():
        return None
    if not np.all(lift.max(axis=0) > 0.032):
        return None
    # Estimate the landing displacement from the current foot, then compare
    # the toe contact with the earlier visual fix in the same odometry frame.
    landing = odom.poses[foot, :3] + cmd.ref[end, foot, :3] - cmd.ref[i, foot, :3]
    # A loaded final swing tends to brake early. Use a small stride-dependent
    # forward allowance as a heuristic, not a measured foot contact.
    delta = cmd.ref[end, foot, :3] - cmd.ref[i, foot, :3]
    stride = np.linalg.norm(delta[:2])
    heading = rot(cmd.ref[end, foot, 3:]).apply([1.0, 0.0, 0.0])
    aim = landing + heading * min(0.125 * stride, 0.035)
    shift = goal[:2] - aim[:2]
    gap = float(np.linalg.norm(shift))
    if not 0.002 < gap < 0.195:
        return None
    shift *= min(0.93, 0.114 / gap)
    swing = np.flatnonzero(lift.max(1) > 0.001)
    t = np.arange(i, len(cmd.ref))
    elapsed = (t - i - swing[0]) / (swing[-1] - swing[0])
    cmd.ref[i:, :4, :2] += smooth(elapsed)[:, None, None] * shift
    for j in range(2):
        weight = np.maximum(lift[:, j] - 0.001, 0).cumsum()
        weight /= weight[-1]
        cmd.ref[i:end, 4 + j, :2] += weight[:, None] * shift
        cmd.ref[end:, 4 + j, :2] += shift
        if 4 + j == foot:
            cmd.ref[i:end, foot, 2] += 0.038 * lift[:, j] / lift[:, j].max()
    cmd.check(12)
    return {"event": "place_toe", "tick": i, "until": end, "predicted_gap_m": gap, "shift": shift.tolist()}
