"""Independent check on published 25 Hz reference inputs. Never used by the planner."""

import gzip
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Slerp

from .agent import save
from .curves import rot, quat
from .model import DT, ROOT, World
from .plan import synergy
from .sim import Command, run
from .verify import tracking, common


def published(key, tag="rp1"):
    path = ROOT / "references"
    meta = json.loads((path / (key + ".json")).read_text())
    rp = next(r for r in meta["robots"] if r["tag"] == tag)
    blob = gzip.decompress((path / (meta["bin_file"] + ".gz")).read_bytes())

    def xyzq(offset, count=6):
        data = np.frombuffer(blob, "<f4", meta["num_frames"] * count * 7, offset=offset)
        p = data.astype(float).reshape(-1, count, 7)
        p[:, :, :2] -= rp["offset_xy"]
        p[:, :, 3:] /= np.linalg.norm(p[:, :, 3:], axis=-1, keepdims=True)
        return p

    out = dict(ref=xyzq(rp["ref_kp_offset"]), actual=xyzq(rp["act_kp_offset"]))
    for item in meta["props"]:
        if item["name"] == tag + "_target_box":
            out["object"] = xyzq(item["pose_offset"], 1)[:, 0]
    return out, meta, rp


def upsample(p, rate):
    t = np.arange(len(p)) / rate
    clock = np.linspace(0, t[-1], round(t[-1] / DT) + 1)
    ref = np.empty((len(clock), 6, 7))
    ref[:, :, :3] = CubicSpline(t, p[:, :, :3])(clock)
    for j in range(6):
        ref[:, j, 3:] = quat(Slerp(t, rot(p[:, j, 3:]))(clock))
    return ref, clock


def comparison(key, dest, tag="rp1", deploy=None):
    orig, meta, rp = published(key, tag)
    assert meta["fps"] == 25
    ref, t = upsample(orig["ref"], meta["fps"])
    scene = {} if key == "sparse6d" else json.loads((ROOT / "plans/box_scene.json").read_text())
    if key != "sparse6d":
        scene["root_xy"] = ref[0, 0, :2].tolist()
    if tag == "g1":
        scene["robot"] = "g1_o6"
        if key != "sparse6d":
            xyz = orig["object"][0, :3]
            scene["objects"]["box"]["xyz"] = xyz.round(5).tolist()
            scene["objects"]["platform"]["xyz"][:2] = xyz[:2].round(5).tolist()
    w = World(scene, deploy=deploy)
    fingers = np.zeros((len(t), len(w.fingers)))
    # The 25 Hz file does not provide the original controller's finger commands.
    # Use explicit approximate gestures. Never splice in recorded robot states.
    if key == "sparse6d":
        times = [0.0, 0.6, 1.9, 2.2, 3.5, 3.8, 5.3, 7.5, t[-1]]
        keys = ["open", "open", "wrap", "wrap", "pinch", "pinch", "open", "open", "open"]
        fingers[:] = np.stack(
            [
                np.interp(t, times, x)
                for x in np.array([np.tile(synergy(k, robot=w.robot), 2) for k in keys]).T
            ],
            axis=-1,
        )
    else:
        fingers[:] = np.tile(synergy("brace", 0.8, robot=w.robot), 2)
    cmd = Command(ref, fingers, np.zeros(len(t)))
    log = run(w, cmd, "box" if "object" in orig else None)
    local = {k: log[k][::2] for k in ("actual", "ref")}
    p0, a0 = tracking(orig)
    p1, a1 = tracking(local)
    fields = ("pelvis", "torso", "left_wrist", "right_wrist", "left_ankle", "right_ankle")

    def errors(p, a):
        return dict(
            wrist_mean_cm=100 * p[:, 2:4].mean(),
            wrist_mean_deg=a[:, 2:4].mean(),
            ankle_mean_cm=100 * p[:, 4:6].mean(),
            ankle_mean_deg=a[:, 4:6].mean(),
            position_cm_except_torso={k: 100 * p[:, i].mean() for i, k in enumerate(fields) if i != 1},
            rotation_deg={k: a[:, i].mean() for i, k in enumerate(fields)},
        )

    summary = dict(
        dataset=meta["demo_id"],
        reference_robot=rp["label"],
        local_robot=w.label,
        fps=meta["fps"],
        frames=len(p0),
        max_input_discrepancy_m=float(np.max(np.abs(local["ref"][:, :, :3] - orig["ref"][:, :, :3]))),
        public=errors(p0, a0),
        local=errors(p1, a1),
        measured_stability=common(log),
        phase_mean=[],
    )
    labels = np.asarray(meta["phase_labels"])
    for label in dict.fromkeys(labels):
        idx = labels == label
        summary["phase_mean"].append(
            dict(name=label, public=errors(p0[idx], a0[idx]), local=errors(p1[idx], a1[idx]))
        )
    if key == "box":
        for k, o in (("public", orig), ("local", log)):
            obj = o["object"]
            summary[k].update(
                final_lift_m=float(obj[-1, 2] - obj[0, 2]),
                final_tilt_deg=float(
                    np.degrees(np.arccos(rot(obj[-1, 3:]).as_matrix()[2, 2].clip(-1, 1)))
                ),
            )
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "local.npz", **log)
    save(dest / "comparison.json", summary)
    return summary


if __name__ == "__main__":
    for name in ("sparse6d", "box"):
        summary = comparison(name, ROOT / "results/compare" / name)
        print(name, {k: v for k, v in summary.items() if k != "phase_mean"})
