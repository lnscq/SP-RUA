"""Recompile saved DSL and repeat unbroken simulation, or independently rescore positions."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import mujoco as mj

from s2b.agent import save
from s2b.model import World, DT
from .scene import TASKS, checker, validate_progress, xml_path
from .motion import compile_phases
from .episode import Driver, save_run, jsonable


# "native" means the source integrator options with our G1+O6 replacement.
# "implicit" changes only that integrator. "fine" reduces the step on the
# controller's normal contact settings. None of these change stored traces.
MODES = ("native", "implicit", "fine", "standard")


def integrate(w, mode):
    opt = w.m.opt
    if mode in ("native", "implicit"):
        loc = w.scene["locoman"]
        src = mj.MjModel.from_xml_path(str(xml_path(loc["task"], loc["scene"])))
        for attr in (
            "timestep",
            "solver",
            "iterations",
            "ls_iterations",
            "cone",
            "impratio",
            "integrator",
            "tolerance",
            "ls_tolerance",
            "noslip_iterations",
            "gravity",
        ):
            setattr(opt, attr, getattr(src.opt, attr))
        if mode == "implicit":
            opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    elif mode == "fine":
        opt.timestep = 0.0005
    elif mode != "standard":
        raise ValueError(mode)
    return dict(
        mujoco=mj.__version__,
        mode=mode,
        physics_hz=round(1 / opt.timestep),
        integrator=mj.mjtIntegrator(opt.integrator).name,
        cone=mj.mjtCone(opt.cone).name,
        impratio=float(opt.impratio),
        iterations=int(opt.iterations),
    )


def rescore(w, path, log, result):
    """No control is generated here. Score the archived trace with the independent checker."""
    score = checker(w)
    d = mj.MjData(w.m)
    n = len(log["qpos"])
    assert n == result["control_steps"] + 1 and n <= round(w.scene["locoman"]["seconds"] / DT) + 1
    assert np.allclose(log["time"], np.arange(n) * DT, atol=1e-10)
    persistent = getattr(score, "persistent_success", False)
    first = None
    fall = 0
    for i in range(n):
        d.time = 0.4 + i * DT
        d.qpos[:] = log["qpos"][i]
        d.qvel[:] = log["qvel"][i]
        mj.mj_forward(w.m, d)
        c = score.evaluate(d, i * DT)
        if c["success"] and first is None:
            first = i * DT
        if i:
            fallen = not getattr(score, "handles_fall_detection", False) and (
                d.xpos[w.kp[0], 2] < 0.4 or d.xmat[w.kp[0], 8] < 0.25
            )
            fall = fall + 1 if fallen else 0
            if c.get("failure", False) or (c["success"] and not persistent) or fall >= 25:
                break
    if persistent and c["success"]:
        assert i == round(w.scene["locoman"]["seconds"] / DT)
    steps = validate_progress(c)
    actual = [s["elapsed"] for s in c["step_results"]]
    recorded = [s["elapsed"] for s in result["criteria"]["step_results"]]
    return dict(
        mujoco=mj.__version__,
        normalized_score=c["normalized_score"],
        completed=steps,
        elapsed=i * DT,
        first=first,
        steps=actual,
        persistent=bool(persistent),
        matched=(
            i == n - 1
            and first == result["first_success_s"]
            and c["normalized_score"] == result["normalized_score"]
            and bool(c["success"]) == (result["status"] == "success")
            and recorded == actual
        ),
    )


def resolve(folder):
    if not (folder / "plan.json").exists():
        rel = json.loads((folder / "result.json").read_text()).get("folder")
        if rel:
            folder = folder / rel
    return folder


def entry(arg):
    folder, mode, out = arg
    sub = resolve(folder)
    if not (sub / "plan.json").exists():
        return dict(matched=False, reason="no valid plan")
    plan = json.loads((sub / "plan.json").read_text())
    result = json.loads((sub / "result.json").read_text())
    w = World(plan["scene"])
    with np.load(sub / "rollout.npz", allow_pickle=False) as src:
        if mode == "rescore":
            return rescore(w, sub, src, result)
        cmd = compile_phases(w, plan["program"]["phases"])
        with np.load(sub / "command.npz", allow_pickle=False) as archive:
            for k in ("ref", "fingers", "hold"):
                np.testing.assert_allclose(getattr(cmd, k), archive[k], rtol=0, atol=1e-9)
        if mode in MODES:
            config = integrate(w, mode)
            log, r = Driver(w).run(cmd)
            save_run(out / folder.name, cmd, log, r)
            save(out / folder.name / "plan.json", dict(plan, physics=config))
            return dict(
                **config,
                sim_seconds=r["sim_seconds"],
                first_success_s=r["first_success_s"],
                score=r["normalized_score"],
                status=r["status"],
                reason=r["reason"],
                fall=r["metrics"]["fall_seen"],
                max_depth_mm=round(1000 * r["metrics"]["max_depth_m"], 3),
                max_right_index_rad=round(float(log["qpos"][:, w.fq[8]].max()), 5),
            )
        if "physics" in plan:
            config = integrate(w, plan["physics"]["mode"])
            if config != plan["physics"]:
                raise ValueError("run replay in the recorded MuJoCo version")
        log, r = Driver(w).run(cmd)
        err = {}
        for key in src.files:
            if src[key].shape != log[key].shape:
                err[key] = None
            else:
                err[key] = float(
                    np.max(abs(src[key].astype(float) - log[key].astype(float)), initial=0.0)
                )
        agree = all(v is not None and v < 1e-8 for v in err.values())
        return dict(
            mujoco=mj.__version__,
            matched=bool(
                agree
                and r["criteria"] == result["criteria"]
                and r["status"] == result["status"]
                and r["sim_seconds"] == result["sim_seconds"]
            ),
            max_absolute_error=err,
            status=r["status"],
            score=r["normalized_score"],
            time=r["sim_seconds"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=("replay", "rescore", *MODES), default="replay")
    p.add_argument("--out", type=Path)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    a = p.parse_args()
    out = a.out or a.folder
    if a.mode in MODES and (not a.out or a.out.resolve() == a.folder.resolve()):
        p.error("use a separate --out folder for additional simulation")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.folder / task, a.mode, out) for task in a.tasks]
    with ProcessPoolExecutor(min(len(jobs), 5)) as pool:
        rows = dict(zip(a.tasks, pool.map(entry, jobs)))
    for k, row in rows.items():
        print(k, row, flush=True)
    save(out / f"{a.mode}_{mj.__version__}.json", jsonable(rows))
    if any(r.get("matched") is False for r in rows.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
