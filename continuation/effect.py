"""A small action-conditioned predictor of sensor-observable grasp and placement effects."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from s2b.curves import rot
from s2b.experience.coupling import active_hand, at
from s2b.experience.hardware import frame
from s2b.model import DT

HEADS = ("retention", "release_distance_m", "release_tilt_rad", "visual_stability")
SCALES = np.array([1.0, 0.25, 1.0, 1.0])
PARAMETERS = {
    "fine": 0.0,
    "guided": 0.0,
    "gain": 0.0,
    "sight": 1.0,
    "lat_cap": 0.037,
    "lat_gain": 1.0,
    "z_gain": 0.83,
    "cap": 0.095,
    "grip_x": 0.0,
    "grip_y": 0.0,
    "grip_z": 0.0,
    "opp": 1.15,
    "vertical": 1.0,
    "deposit": 0.0,
    "delay": 0.0,
    "gap_z": 0.016,
    "stagger": 0.0,
    "xy": 0.7,
    "release_opp": 1.1,
}
N_GEOMETRY = 10
N_BODY = 11


def encode(f, poses, cmd, k):
    """Use only the pre-action object estimate, robot FK and unexecuted reference candidate."""
    poses = np.asarray(poses)
    if poses.shape != (6, 7):
        raise ValueError("missing opening posture")
    u, v = frame(f["angle"])
    basis = np.stack([u, v, [0, 0, 1]])
    c = np.asarray(f["center"])
    g = np.asarray(f["goal"])
    obj = [
        f["width"],
        f["height"],
        f["support"],
        *((c - poses[0, :3]) @ basis.T),
        *((g - c) @ basis.T),
        float(f["role"] == "level"),
    ]
    h = active_hand(cmd)
    arm = 2 + h
    s = 1 - 2 * h
    start = poses[0, :3]
    body = [
        start[2],
        np.linalg.norm(poses[4, :2] - poses[5, :2]),
        *rot(poses[1, 3:]).apply([0, 0, 1]),
        *((poses[arm, :3] - start) @ basis.T),
        *rot(poses[arm, 3:]).apply([1, 0, 0]),
    ]
    if len(obj) != N_GEOMETRY or len(body) != N_BODY:
        raise ValueError("malformed state")
    act = [s]
    for phase, anchor in [("inspect", c), ("grasp", c), ("lift", c), ("transport", g), ("position", g)]:
        j = at(cmd, phase)
        palm = cmd.ref[j, arm]
        tool = rot(palm[3:]).apply([0.140, -s * 0.052, 0.013])
        contact = palm[:3] + tool
        delta = (contact - anchor) @ basis.T
        reach = contact - cmd.ref[j, 0, :3]
        act.extend([*delta, *tool, np.linalg.norm(reach), reach[2], (j - at(cmd, phase, True)) * DT])
    act.extend(float(k.get(name, default)) for name, default in PARAMETERS.items())
    x = np.asarray([*obj, *body, *act], float)
    if not np.isfinite(x).all():
        raise ValueError("invalid physical features")
    return x


def predict(x, weights):
    z = np.clip((np.asarray(x) - weights["center"]) / weights["scale"], -4, 4)
    out = []
    for i in range(int(weights["members"].item())):
        h = np.tanh(z @ weights[f"{i}_w"] + weights[f"{i}_b"])
        y = h @ weights[f"{i}_v"] + weights[f"{i}_c"]
        out.append(SCALES / (1 + np.exp(-np.clip(y, -30, 30))))
    return np.stack(out)


@lru_cache(maxsize=1)
def load():
    with np.load(Path(__file__).with_name("effect.npz"), allow_pickle=False) as raw:
        return {name: raw[name] for name in raw.files}


def envelope(f):
    """Lengths in metres, in-plane transport span and support type. No global pose or label."""
    span = np.linalg.norm(np.subtract(f["goal"], f["center"])[:2])
    return np.array(
        [
            f["width"],
            f["height"],
            f["support"],
            f["goal"][2] - f["support"],
            span,
            float(f["role"] == "level"),
        ]
    )


def coverage(shape, atlas):
    """Require two independent starts with nearby shape and relative placement."""
    delta = (atlas - shape) / np.array([0.018, 0.045, 0.12, 0.13, 0.19, 0.45])
    distance = np.sort(np.linalg.norm(delta, axis=1))
    return bool(len(distance) > 1 and distance[1] <= 1.0), float(distance[1]) if len(distance) > 1 else None


def forecast(candidates, poses, weights):
    output = {}
    sampled = {}
    for name, trial in candidates.items():
        feat = trial.record["features"]
        k = trial.runner.policy.k
        x = encode(feat, poses, trial.runner.cmd, k)
        y = predict(x, weights)
        hold, err, _tilt, visual = y.T
        level = feat["role"] == "level"
        cue = visual if level else np.exp(-err / 0.09)
        quality = hold * (0.55 + 0.45 * cue)
        sampled[name] = quality
        output[name] = {
            "sustained_grip": round(float(np.mean(hold)), 3),
            "release_distance_mm": round(float(np.mean(err)) * 1000),
            "estimated_quality": round(float(quality.mean()), 3),
            "spread": round(float(quality.std()), 3),
        }
        if level:
            output[name]["stable_appearance"] = round(float(np.mean(visual)), 3)
    order = sorted(sampled, key=lambda name: -sampled[name].mean())
    if len(order) < 2:
        return output, None
    margin = sampled[order[0]] - sampled[order[1]]
    if margin.mean() < 0.045 or (margin > 0).mean() < 0.70:
        return output, None
    return output, order[0]
