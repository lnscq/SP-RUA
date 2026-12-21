"""Compare trackers or scene variants, holding the entire guided program fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from s2b.agent import save
from .audit import resolve
from .episode import Driver, save_run
from .live import DATA, sha
from .motion import compile_phases
from .scene import TASKS, DEFAULT, load, xml_path

VARIANTS = {
    "base": ("scene_10", "g1_o6_base"),
    "final": ("scene_10", "g1_o6_final"),
    **{k: (k, DEFAULT) for k in ("scene_00", "scene_01", "scene_13")},
}


def test(job):
    root, dest, variant, task = job
    folder = resolve(root / task)
    scene, tracker = VARIANTS[variant]
    w = load(task, scene, tracker)
    plan = json.loads((folder / "plan.json").read_text())
    if plan["scene"]["locoman"]["task"] != task:
        raise ValueError(task)
    cmd = compile_phases(w, plan["program"]["phases"])
    with np.load(folder / "command.npz") as a:
        for k in ("ref", "fingers", "hold"):
            np.testing.assert_array_equal(getattr(cmd, k), a[k])
    folder_out = dest / variant / task
    plan.update(
        scene=w.scene,
        tracker_sha256=sha(w.deploy.with_suffix(".onnx")),
        original_plan_sha256=sha(folder / "plan.json"),
        variant=variant,
        source="frozen guided program with identical command arrays",
    )
    if (folder_out / "plan.json").exists():
        if json.loads((folder_out / "plan.json").read_text()) != plan:
            raise ValueError("Choose a new comparison directory for a different plan")
        result = json.loads((folder_out / "result.json").read_text())
    else:
        log, result = Driver(w).run(cmd)
        save_run(folder_out, cmd, log, result)
        save(folder_out / "plan.json", plan)
    m = result["metrics"]
    with np.load(folder / "rollout.npz") as x, np.load(folder_out / "rollout.npz") as y:
        same_trace = np.array_equal(x["qpos"], y["qpos"])
        same_initial = np.array_equal(x["qpos"][0], y["qpos"][0])
    summary = dict(
        task=task,
        scene=scene,
        tracker=tracker,
        source_command_sha256=sha(folder / "command.npz"),
        command_identical=True,
        same_initial_qpos=same_initial,
        same_qpos_trace=same_trace,
        status=result["status"],
        reason=result["reason"],
        score=result["normalized_score"],
        progress=result["criteria"]["completed_atomic_steps"],
        first_s=result["first_success_s"],
        wrist_cm=m["wrist_mean_error_m"] * 100,
        ankle_cm=m["ankle_mean_error_m"] * 100,
        fall=m["fall_seen"],
        sim_seconds=result["sim_seconds"],
    )
    print(
        variant,
        task,
        summary["status"],
        summary["score"],
        summary["reason"],
        round(summary["wrist_cm"], 2),
        flush=True,
    )
    return variant, task, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA / "guided")
    parser.add_argument("--out", type=Path, default=DATA / "comparisons")
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=["base", "scene_00", "scene_01", "scene_13"]
    )
    parser.add_argument("--workers", type=int, default=12)
    opt = parser.parse_args()
    jobs = [
        (opt.root, opt.out, k, task)
        for k in opt.variants
        for task in TASKS
        if xml_path(task, VARIANTS[k][0]).exists()
    ]
    rows = {k: {} for k in opt.variants}
    with ProcessPoolExecutor(opt.workers) as pool:
        for k, task, entry in pool.map(test, jobs):
            rows[k][task] = entry
    for k, entry in rows.items():
        save(opt.out / k / "summary.json", entry)


if __name__ == "__main__":
    main()
