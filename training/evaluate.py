"""Evaluate the frozen six-keypoint tracker on the full G1 + O6 physics model."""

from pathlib import Path
import argparse, json
import numpy as np
from s2b.model import ROOT, World
from s2b.agent import save
from s2b.sim import run
from s2b.compare import comparison
from s2b.plan import compile_plan, make_lift
from s2b.verify import common, evaluate, tracking


def test(deploy, out, duration=8.0, checks=("stand", "sparse", "box")):
    out.mkdir(exist_ok=True, parents=True)
    summary = {}
    if "stand" in checks:
        w = World({"robot": "g1_o6"}, deploy=deploy)
        spec = dict(phases=[dict(op="wait", name="stand", duration=duration)])
        cmd = compile_plan(w, spec)
        log = run(w, cmd)
        pos, ang = tracking(log)
        t = common(log)
        t.update(
            end_pelvis_z_m=float(log["qpos"][-1, 2]),
            max_pelvis_xy_m=float(np.linalg.norm(log["qpos"][:, :2], axis=-1).max()),
            settled_hand_jitter_m=float(log["palm"][-50:].std(axis=0).max()),
            settled_wrist_error_m=float(pos[-50:, 2:4].mean()),
            settled_wrist_angle_deg=float(ang[-50:, 2:4].mean()),
        )
        summary["stand"] = t
        print("stand", {k: round(v, 4) for k, v in t.items()}, flush=True)
        np.savez_compressed(out / "stand.npz", **log)
    if "sparse" in checks:
        x = comparison("sparse6d", out / "sparse6d", "g1", deploy=deploy)
        summary["sparse6d"] = x["local"]
        print(
            "sparse6d",
            {k: round(v, 4) for k, v in x["local"].items() if not isinstance(v, dict)},
            "min pelvis z",
            x["measured_stability"]["min_pelvis_z_m"],
            flush=True,
        )
    if "box" in checks:
        scene = json.loads((ROOT / "plans/g1_o6_scene.json").read_text())
        w = World(scene, deploy=deploy)
        spec = make_lift(scene)
        cmd = compile_plan(w, spec)
        log = run(w, cmd, "box")
        result = evaluate(log, cmd, spec)
        summary["box"] = result
        print(
            "box",
            result["failed"],
            {
                k: round(v, 4)
                for k, v in result["metrics"].items()
                if k
                in (
                    "wrist_mean_error_m",
                    "final_lift_m",
                    "peak_object_tilt_deg",
                    "min_pelvis_z_m",
                    "feet_peak_error_m",
                    "normal_left_N",
                    "normal_right_N",
                    "contact_slip_m",
                    "max_depth_m",
                )
            },
            flush=True,
        )
        np.savez_compressed(out / "box.npz", **log)
        save(out / "box_plan.json", spec)
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("deploy", type=Path)
    cmd.add_argument("--folder", type=Path)
    cmd.add_argument("--seconds", type=float, default=8)
    cmd.add_argument("--checks", default="stand,sparse,box")
    a = cmd.parse_args()
    test(a.deploy, a.folder or a.deploy.with_suffix(""), a.seconds, a.checks.split(","))
