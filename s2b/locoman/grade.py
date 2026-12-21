"""Post-hoc LocoMan grading. Requires all frozen before/after traces, including failures."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from s2b.agent import save
from s2b.model import DT, World
from s2b.onboard.reflect import read

from .audit import integrate, rescore
from .episode import FOCUS, jsonable
from .evaluate import FILES
from .freeze import VARIANTS, VIEWS, checksum, verify
from .scene import TASKS, WARMUP, checker, validate_progress


def world_reference(ref, scene):
    """Display conversion only. The controller never receives this transformation."""
    turn = Rotation.from_euler("z", scene["root_yaw"])
    output = ref.copy()
    output[:, :, :3] = ref[:, :, :3] @ turn.as_matrix().T
    output[:, :, :2] += scene["root_xy"]
    r = Rotation.from_quat(ref[:, :, 3:].reshape(-1, 4), scalar_first=True)
    output[:, :, 3:] = (turn * r).as_quat(scalar_first=True).reshape(len(ref), 6, 4)
    return output


def scored(folder):
    device = read(folder / "environment.json")
    scene = device["scene"]
    spec = scene["locoman"]
    task = spec["task"]
    opts = read(folder / "decision.json")
    motion = read(folder / "motion.json")
    if not motion["formal"] or not motion["verify"] or len(motion["matched_frames"]) != 3:
        raise ValueError("not a verified formal rollout")
    w = World(scene)
    if integrate(w, "native") != device["physics"]:
        raise ValueError("physics mismatch")
    d = mj.MjData(w.m)
    with np.load(folder / "archive.npz", allow_pickle=False) as f:
        qpos, qvel = f["qpos"], f["qvel"]
    with np.load(folder / "sensed.npz", allow_pickle=False) as f:
        ref = f["ref"]
    limit = round(spec["seconds"] / DT)
    if len(qpos) != limit + 1 or len(qvel) != limit + 1:
        raise ValueError("truncated control trace")
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError("invalid states")
    first = None
    fall = 0
    criterion = checker(w)
    persistent = bool(getattr(criterion, "persistent_success", False))
    reason = "timeout"
    focus = np.asarray([w.m.geom(name).id for name in FOCUS[task]])
    visual = []
    for i in range(limit + 1):
        d.time = (WARMUP + i) * DT
        d.qpos[:] = qpos[i]
        d.qvel[:] = qvel[i]
        mj.mj_forward(w.m, d)
        visual.append((w.poses(d).copy(), d.geom_xpos[focus].copy()))
        c = criterion.evaluate(d, i * DT)
        if not i:
            continue
        if c.get("failure", False):
            reason = c["reason"]
            break
        if c["success"]:
            if first is None:
                first = i * DT
            if not persistent:
                reason = c["reason"]
                break
        fallen = not getattr(criterion, "handles_fall_detection", False) and (
            d.xpos[w.kp[0], 2] < 0.4 or d.xmat[w.kp[0], 8] < 0.25
        )
        fall = fall + 1 if fallen else 0
        if fall >= 25:
            reason = "robot_fell"
            break
        if i == limit and c["success"]:
            reason = c["reason"]
    completed = validate_progress(c)
    status = bool(c["success"] and not c.get("failure", False)) and (not persistent or i == limit)
    if opts["planning_error"] and status:
        raise ValueError("success with no grounded command")
    result = jsonable(
        dict(
            **spec,
            formal=True,
            valid_trial=True,
            reason=reason,
            status="success" if status else "fail",
            criteria=c,
            normalized_score=c["normalized_score"],
            first_success_s=first,
            control_steps=i,
            physics_steps=i * round(DT / w.m.opt.timestep),
            sim_seconds=i * DT,
            settle_seconds=WARMUP * DT,
            persistent=persistent,
            completed=completed,
            decision=opts,
        )
    )
    times = np.arange(i + 1) * DT
    short = dict(time=times, qpos=qpos[: i + 1], qvel=qvel[: i + 1])
    independent = rescore(w, folder, short, result)
    if not independent["matched"]:
        raise ValueError(f"original rescore mismatch {folder}")
    actual, points = map(np.stack, zip(*visual))
    np.savez_compressed(
        folder / "display.npz",
        time=times,
        focus=points,
        actual=actual,
        ref=world_reference(ref[: i + 1], scene),
    )
    save(folder / "result.json", result)
    save(folder / "rescore.json", jsonable(independent))
    return dict(
        view=folder.parents[1].name,
        task=task,
        variant=folder.name,
        success=int(status),
        progress=float(c["normalized_score"]),
        completed=int(completed),
        steps=len(c["step_results"]),
        elapsed=round(i * DT, 4),
        retrieved=int(opts["retrieved"]),
        error=opts["planning_error"],
        rescore=True,
    )


def inspect(payload):
    folder, hashes = payload
    if {k: checksum(folder / k) for k in FILES} != hashes:
        raise ValueError(f"altered trace {folder}")
    return scored(folder)


def matrix(root):
    verify(root)
    base = root / "evaluation"
    sealed = read(base / "sealed.json")
    if checksum(root / "freeze" / "manifest.json") != sealed["manifest"]:
        raise ValueError("wrong freeze")
    expected = [f"evaluation/{pose}/{task}/{tag}" for pose in VIEWS for task in TASKS for tag in VARIANTS]
    if sorted(sealed["trials"]) != sorted(expected):
        raise ValueError("incomplete evaluation matrix")
    return [(root / name, sealed["trials"][name]) for name in expected]


def summary(rows,design=None):
    groups = {}
    for name, views in design or [("nominal", ("home",)), ("shifted", VIEWS[1:])]:
        results = {}
        for tag in VARIANTS:
            selected = [r for r in rows if r["view"] in views and r["variant"] == tag]
            results[tag] = dict(
                success=sum(x["success"] for x in selected),
                n=len(selected),
                completed=sum(x["completed"] for x in selected),
                steps=sum(x["steps"] for x in selected),
                mean_progress=round(float(np.mean([x["progress"] for x in selected])), 5),
                ungrounded=sum(bool(x["error"]) for x in selected),
                by_task={k: sum(x["success"] for x in selected if x["task"] == k) for k in TASKS if any(item["task"]==k for item in selected)},
            )
        groups[name] = results
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    cases = matrix(a.root)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(inspect, cases))
    report = summary(rows)
    dest = a.root / "evaluation"
    save(dest / "summary.json", report)
    with (dest / "matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key, data in report.items():
        print(key, data, flush=True)


if __name__ == "__main__":
    main()
