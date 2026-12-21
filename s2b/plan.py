"""A small declarative PlanSpec. No teleoperation, IK or recorded motion inputs."""

from copy import deepcopy

import numpy as np

from .curves import degrees, fit_poses, quat, rot, smooth
from .sim import Command


def synergy(kind, amount=1.0, robot="rp1_dh116s"):
    """Return joint targets in the selected hand controller’s motor order."""
    if not 0 <= amount <= 1:
        raise ValueError("synergy intensity must lie in [0,1]")
    if robot == "g1_o6":
        from .g1_o6 import synergy as o6_synergy

        return o6_synergy(kind, amount)
    shapes = {
        "open": [0] * 11,
        "brace": [0.0, 0.0, 0.0] + [0.2, 0.2] * 4,
        "wrap": [1.4, 0.7, 0.9] + [1.0, 1.25] * 4,
        "pinch": [1.55, 0.48, 0.6, 0.75, 0.94] + [0.12, 0.1] * 3,
        "hook": [0.35, 0.3, 0.2] + [0.35, 1.5] * 4,
        "point": [1.1, 0.7, 0.6, 0.0, 0.0] + [1.0, 1.3] * 3,
    }
    return np.asarray(shapes[kind]) * amount


def object_frame(scene, name):
    if name == "root":
        return np.r_[scene.get("root_xy", [0.0, 0.0]), 0.0], degrees([0.0, 0.0, 0.0])
    if name == "world":
        return np.zeros(3), degrees([0.0, 0.0, 0.0])
    obj = scene["objects"][name]
    return np.asarray(obj["xyz"]), rot(obj.get("quat", [1, 0, 0, 0]))


def target_wrist(profile, side, palm_xyz, rotation, grasp_delta=None):
    offset = profile.palm[side]
    if grasp_delta is not None:
        offset = offset + np.asarray(grasp_delta)
    return np.r_[palm_xyz - rotation.apply(offset), quat(rotation)]


def posture(profile, settings):
    """Resolve hip hinge and pelvis lowering in Cartesian space. No joint edits."""
    pose = profile.rest.copy()
    z0 = pose[0, 2]
    pitch = np.clip(settings.get("pitch_deg", 0.0), -15.0, 58.0)
    roll = settings.get("roll_deg", 0.0)
    yaw = settings.get("yaw_deg", 0.0)
    delta = settings.get("xy", [0.0, 0.0])
    pose[0, :2] += delta
    pose[0, 2] -= np.clip(settings.get("drop", 0.0), 0.0, 0.28 * z0)
    rp = degrees([roll, 0.86 * pitch, yaw])
    rt = degrees([roll, pitch, yaw + settings.get("turn_deg", 0.0)])
    pose[0, 3:] = quat(rp)
    pose[1, :3] = pose[0, :3] + rp.apply(profile.rest[1, :3] - profile.rest[0, :3])
    pose[1, 3:] = quat(rt)
    return pose[:2]


def check_segment(a, b, item, padding=0.0):
    """Slab test of a line segment against an inflated oriented box."""
    if item.get("type", "box") != "box":
        raise ValueError("clearance checks require box geometry")
    u, v = rot(item.get("quat", [1, 0, 0, 0])).inv().apply(np.array([a, b]) - item["xyz"])
    half = np.array(item["size"]) + padding
    t0, t1 = 0.0, 1.0
    for x, d, r in zip(u, v - u, half):
        if abs(d) < 1e-10:
            if abs(x) > r:
                return False
        else:
            near, far = sorted(((-r - x) / d, (r - x) / d))
            t0, t1 = max(near, t0), min(far, t1)
            if t0 > t1:
                return False
    return True


def _endpoint(p, scene, spec, prev, phase):
    pose, fingers = (x.copy() for x in prev)
    kind = phase["op"]
    if kind == "rest":
        return p.rest.copy(), np.zeros_like(p.finger_hi)
    if kind not in ("pair", "pose", "wait"):
        raise ValueError(f"unknown phase op {kind!r}")
    if "posture" in phase:
        pose[:2] = posture(p, phase["posture"])
    if kind == "pair":
        # Mirrored palm targets referred to the object's two side faces.
        target = phase.get("frame", spec["target"])
        origin, base = object_frame(scene, target)
        hw = scene["objects"][target]["size"][1]
        grip = spec.get("grip", {})
        for k, s in enumerate((1, -1)):
            point = np.array(
                [grip.get("forward", 0), s * (hw + phase["gap"]), grip.get("height", 0)]
            ) + phase.get("translate", [0, 0, 0])
            r = base * degrees(
                [s * grip.get("roll_deg", 0), grip.get("pitch_deg", 0), s * grip.get("yaw_deg", 0)]
            )
            pose[2 + k] = target_wrist(p, k, origin + base.apply(point), r)
    for k, name in enumerate(("left", "right")):
        if name in phase:
            hand = phase[name]
            origin, base = object_frame(scene, hand["frame"])
            pose[2 + k] = target_wrist(
                p,
                k,
                origin + base.apply(hand["palm"]),
                base * degrees(hand["rpy_deg"]),
                hand.get("grasp_delta"),
            )
        foot = phase.get(name + "_foot")
        if foot is not None:
            pose[4 + k, :3] = p.rest[4 + k, :3] + foot["offset"]
            pose[4 + k, 3:] = quat(degrees(foot.get("rpy_deg", [0, 0, 0])))
        synergy_spec = phase.get(name + "_fingers", phase.get("fingers"))
        if synergy_spec:
            width = len(fingers) // 2
            fingers[k * width : (k + 1) * width] = synergy(*synergy_spec, robot=p.robot)
    return pose, fingers


def limit_reach(profile, pose):
    center = pose[1, :3] + rot(pose[1, 3:]).apply(profile.shoulder)
    r = pose[2:4, :3] - center
    norm = np.linalg.norm(r, axis=1)
    length = np.minimum(profile.reach, profile.reach_bound)
    pose[2:4, :3] = center + r * np.minimum(1.0, length / np.maximum(norm, 1e-9))[:, None]
    return np.maximum(0.0, norm - length)


def compile_plan(w, spec):
    p = w.profile
    times, poses, synergies, flags = [0.0], [p.rest], [np.zeros_like(p.finger_hi)], [0.0]
    phases, clipped, inserted = {}, {}, []
    for phase in spec["phases"]:
        name = phase["name"]
        if name in phases or phase["duration"] <= 0:
            raise ValueError("phases require distinct names and positive durations")
        pose, fingers = _endpoint(p, w.scene, spec, (poses[-1], synergies[-1]), phase)
        cut = limit_reach(p, pose) if phase["op"] in ("pair", "pose") else np.zeros(2)
        if cut.max() > 1e-8:
            clipped[name] = cut.tolist()
        begin, end = times[-1], times[-1] + phase["duration"]
        # Optional two vertical clearance knots around an unrelated obstacle.
        if "avoid" in phase:
            obstacle = w.scene["objects"][phase["avoid"]]
            height = (
                obstacle["xyz"][2]
                + np.abs(rot(obstacle.get("quat", [1, 0, 0, 0])).as_matrix()[2]) @ obstacle["size"]
                + 0.09
            )
            a, b = poses[-1].copy(), pose.copy()
            active = [k for k in range(2, 6) if check_segment(a[k, :3], b[k, :3], obstacle, 0.045)]
            if active:
                for node in (a, b):
                    node[active, 2] = np.maximum(node[active, 2], height)
                    if limit_reach(p, node).max() > 1e-5:
                        raise ValueError(f"unreachable clearance knot in {name}")
                for k in active:
                    path = [poses[-1][k, :3], a[k, :3], b[k, :3], pose[k, :3]]
                    if any(check_segment(u, v, obstacle, 0.045) for u, v in zip(path, path[1:])):
                        raise ValueError(f"no vertical clearance in {name}")
                poses.extend([a, b])
                times.extend([begin + (end - begin) * f for f in (0.3, 0.7)])
                synergies.extend([synergies[-1], fingers])
                flags.extend([flags[-1]] * 2)
                inserted.append(name)
        times.append(end)
        poses.append(pose)
        synergies.append(fingers)
        flags.append(float(phase.get("hold", flags[-1])))
        phases[name] = [begin, end]
    ref, t, stats = fit_poses(times, poses)
    scale = stats["clock_scale"]
    phases = {k: [a * scale, b * scale] for k, (a, b) in phases.items()}
    times, synergies = np.array(times), np.array(synergies)
    k = (times.searchsorted(t, side="right") - 1).clip(0, len(times) - 2)
    u = smooth((t - times[k]) / (times[k + 1] - times[k]))[:, None]
    f = (1 - u) * synergies[k] + u * synergies[k + 1]
    h = np.asarray(flags)[k + 1]
    stats.update(reach_clips_m=clipped, clearance_in=inserted)
    return Command(ref, f.clip(0, p.finger_hi), h, phases, stats)


def make_lift(scene, target="box", lift=0.26):
    """Scene-conditioned task author. Defaults are heuristic, not the authors' code."""
    item = scene["objects"][target]
    if "mass" not in item or item.get("type", "box") != "box":
        raise ValueError("two-sided lift needs a dynamic box")
    low = max(0.0, 0.78 - item["xyz"][2])
    hinge = dict(xy=[-min(0.04, low * 0.19), 0.0], drop=0.4375 * low, pitch_deg=min(58.0, 125 * low))
    return dict(
        task="lift",
        target=target,
        scene=deepcopy(scene),
        goal=dict(
            lift=lift,
            min_lift=0.20,
            tolerance=0.008,
            min_upright=0.99,
            max_slip=0.01,
            max_depth=0.003,
            hold_seconds=0.6,
        ),
        grip=dict(forward=0.015, height=0.011, yaw_deg=0.0),
        phases=[
            dict(name="assess", op="wait", duration=0.4),
            dict(
                name="reach", op="pair", duration=1.3, gap=0.035, posture=hinge, fingers=["brace", 0.8]
            ),
            dict(name="clamp", op="pair", duration=0.85, gap=-0.045),
            dict(name="preload", op="wait", duration=0.30),
            dict(
                name="lift",
                op="pair",
                duration=1.85,
                gap=-0.045,
                posture={},
                translate=[0.0, 0.0, lift],
            ),
            dict(name="steady", op="wait", duration=0.8),
        ],
    )
