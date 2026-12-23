"""Recheck the lid and guide an occupied hand over the opening before uncaging."""

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from s2b.curves import rot, smooth
from s2b.experience.hardware import frame
from s2b.experience.sensitivity import cap
from s2b.locoman.motion import wrap
from s2b.model import DT
from s2b.onboard.vision import project

from . import bridge, receiver


def sample(face, origin, axes, K, rgb):
    direction, lateral = frame(face["angle"])
    along = np.linspace(-0.34, 0.34, 17)
    across = np.linspace(-0.32, 0.32, 15)
    sites = (
        np.array(face["center"])
        + direction * face["depth"] * along[:, None, None]
        + lateral * face["width"] * across[None, :, None]
    )
    uv = project(sites, K, origin, axes)
    if (
        np.min((sites - origin) @ axes[:, 2]) < 0.12
        or np.any(uv < 1)
        or np.any(uv >= np.array(rgb.shape[:2][::-1]) - 2)
        or np.ptp(uv[..., 0]) < 16
    ):
        return None
    return cv2.remap(rgb, uv.astype("float32"), None, cv2.INTER_LINEAR).astype(float).mean(axis=-1)


def witness(scan, face, odom, lens, rgb):
    """Compare equal positions on the projected top before and after the press."""
    start = scan.frames[0]
    pre = sample(
        face,
        np.array(start["origin"]),
        np.array(start["axes"]),
        lens.K,
        np.asarray(Image.open(scan.dest / start["image"]).convert("RGB")),
    )
    after = sample(scan.frame.feature(face), *odom.camera(lens), lens.K, rgb)
    if pre is None or after is None:
        return None
    change = (pre - after) / np.maximum(pre, 35)
    fraction = float((change > 0.34).mean())
    return {
        "darkened": round(fraction, 3),
        "median_contrast": round(float(np.median(change)), 3),
        "spread": round(float(np.percentile(after, 90) - np.percentile(after, 10)), 2),
    }


def exposed(samples):
    """Require repeatable interior contrast. A dark shadow alone is not sufficient to authorize release."""
    return len(samples) >= 2 and all(
        x is not None and x["darkened"] > 0.41 and x["median_contrast"] > 0.23 and x["spread"] > 12
        for x in samples[-2:]
    )


def goal(scan, face, load):
    dst = scan.frame.feature(face)
    u, _ = frame(dst["angle"])
    site = np.array(dst["center"]) - 0.045 * face["depth"] * u
    site[2] += 0.5 * load.f["height"] + np.clip(load.f["width"] * 1.1, 0.066, 0.118)
    return site


def grasp_site(poses, p):
    wr = poses[2 + p.h]
    return wr[:3] + rot(wr[3:]).apply(p.offset())


def hover(cmd, start, takeoff, face, pad, p):
    """Prepare above the lid's swept volume if the opening allows for gait tracking error."""
    from s2b.experience.coupling import at

    height = face["center"][2] + face["depth"] + p.f["height"] / 2 + 0.061
    reserve = min(face["depth"], face["width"]) - p.f["width"]
    if height > 1.06 or reserve < 0.18 or takeoff - start < 84:
        return None
    end = at(cmd, "approach_pad")
    foot = cmd.ref[end, 4 + p.h]
    orientation = rot(foot[3:])
    # Allow for forward lag during weight transfer. Stay within the
    # interior and reserve lateral space for the palm side.
    point = foot[:3] + orientation.apply(
        [0.129 + 0.5 * pad["depth"] + 0.69 * face["depth"], p.s * 0.027, 0]
    )
    point[2] = height
    # Move the held item away from the moving torso, not down into the opening.
    # Stay clear until the lid has been checked, including during the trailing step.
    wrist = 2 + p.h
    offset = orientation.apply(p.offset())
    begin = max(start, takeoff - 72)
    finish = takeoff + 36
    t = np.arange(begin, len(cmd.ref))
    fraction = smooth((t - begin) / (finish - begin))
    before = cmd.ref[begin:, wrist, :3]
    desired = point - offset
    path = before + (desired - before) * fraction[:, None]
    peak = float(np.linalg.norm(np.diff(path, axis=0), axis=1).max() / DT)
    if not np.isfinite(path).all() or peak > 0.88:
        return None
    cmd.ref[begin:, wrist, :3] = path
    cmd.check(12)
    return {
        "event": "high_clearance",
        "tick": start,
        "begin": begin,
        "until": finish,
        "height_m": float(height),
        "clearance_m": float(reserve),
        "speed_m_s": peak,
    }


def ready_to_drop(poses, face, p):
    """Check the live grasp point against the interior while keeping the hand above the moving lid."""
    delta = grasp_site(poses, p) - np.array(face["center"])
    u, v = frame(face["angle"])
    residual = np.array([delta @ u, delta @ v, delta[2]])
    budget = 0.5 * (np.array([face["depth"], face["width"]]) - p.f["width"]) - 0.029
    high = face["depth"] + 0.5 * p.f["height"]
    return bool((np.abs(residual[:2]) < budget).all() and high < residual[2] < high + 0.14), residual


def release_during_step(cmd, i, p):
    """Leave full body references intact. Only change the loaded hand after the decision."""
    if not 0 < i < len(cmd.ref) - 1:
        raise ValueError("invalid opening time")
    cmd.fingers[i + 1 :, 6 * p.h : 6 * p.h + 6] = [0.005, 0.4, 0.02, 0.02, 0.02, 0.02]
    cmd.check(12)


def move_above(cmd, i, odom, scan, face, load, horizon):
    """Stay on the pad and use the measured stance as the base of the loaded reach."""
    stance = bridge.require_support(cmd, i, odom)
    p = receiver.loaded_path(cmd, i)
    anchor = bridge.Frame.stance(cmd.ref[i], p.base)
    desired = goal(scan, face, load)
    if min(face["depth"], face["width"]) < 2.05 * load.f["width"]:
        raise ValueError("opening too narrow")
    dist = float(np.linalg.norm(desired - grasp_site(odom.poses, load)))
    if not 0.04 < dist < 0.58:
        raise ValueError("unsupported placement reach")
    target = anchor.world(stance.local(desired))
    yaw = anchor.yaw + wrap(scan.frame.yaw + face["angle"] - stance.yaw)
    angles = [-load.s * 6.0, 4.0, np.degrees(yaw)]
    orient = Rotation.from_euler("xyz", angles, degrees=True)
    palm = target + orient.apply(p.p.palm[load.h] - load.offset())
    name = ("left", "right")[load.h]
    p.pose(
        "poise", max(1.25, dist * 3.4), body=[0, 0.012 * load.s, 0.022, 19, 0], **{name: [*palm, *angles]}
    )
    p.wait("check_rim", 0.24)
    tail = p.finish()
    if horizon - i - len(tail.ref) < 107:
        raise ValueError("insufficient release time")
    return bridge.attach(cmd, i, tail, horizon, "press"), {
        "seconds": round(p.ticks * DT, 2),
        "reach_m": dist,
    }


def over_mouth(site, target, face, angle, load):
    # Use the measured opening rather than a scene- or item-specific landing tolerance.
    u, v = frame(angle)
    delta = target - site
    clearance = 0.5 * load.f["width"] + 0.018
    xy = np.array([delta @ u, delta @ v])
    margins = np.array([face["depth"], face["width"]]) * 0.5 - clearance - np.abs(xy)
    return bool(margins.min() > 0 and -0.135 < delta[2] < 0.046), delta


def trim(cmd, i, p, delta, horizon):
    if not np.isfinite(delta).all() or np.linalg.norm(delta) > 0.19:
        raise ValueError("large placement residual")
    shift = cap(delta * 0.92, 0.088)
    shift[2] = np.clip(shift[2], -0.06, 0.04)
    path = receiver.loaded_path(cmd, i)
    n = max(24, int(np.ceil(2.25 * np.linalg.norm(shift) / (0.285 * DT))))
    batch = np.tile(path.current, (n + 1, 1, 1))
    batch[:, 2 + p.h, :3] += smooth(np.arange(n + 1) / n)[:, None] * shift
    path.add("align_rim", batch)
    path.wait("check_rim", 0.25)
    if horizon - i - path.ticks < 108:
        raise ValueError("insufficient time to correct and release")
    return bridge.attach(cmd, i, path.finish(), horizon, "trim"), shift


def open_hand(cmd, i, p, horizon):
    # Uncage the thumb and long digits, preserving both soles and the other hand.
    ticks = min(horizon - i - 1, 136)
    if ticks < 82:
        raise ValueError("insufficient time to open")
    path = receiver.loaded_path(cmd, i)
    path.wait("uncage", ticks * DT)
    tail = path.finish()
    tail.fingers[1:, 6 * p.h : 6 * p.h + 6] = [0.005, 0.4, 0.02, 0.02, 0.02, 0.02]
    return bridge.attach(cmd, i, tail, horizon, "rim")
