"""Replan failed held-out cases with local VLM grip edits, keeping every threshold."""

from copy import deepcopy
from pathlib import Path
import argparse
import json

import numpy as np

from scripts.benchmark import modify
from s2b.agent import save, ask, probe, _number, _only
from s2b.harness import accept, attempt
from s2b.model import ROOT, World
from s2b.visual import Camera


def read_triple(plan):
    lift = next(p for p in plan["phases"] if p["name"] == "lift")
    brace = next(p for p in plan["phases"] if "fingers" in p)
    return dict(yaw_deg=plan["grip"]["yaw_deg"], brace=brace["fingers"][1], gap=lift["gap"])


def patch(plan, patch):
    keys = ("yaw_deg", "brace", "gap")
    _only(patch, keys, keys)
    for key, bounds in zip(keys, [(-11, 0), (0.55, 1.0), (-0.06, -0.03)]):
        _number(patch[key], *bounds)
    spec = deepcopy(plan)
    spec["grip"]["yaw_deg"] = patch["yaw_deg"]
    for phase in spec["phases"]:
        if phase.get("gap", 0.0) < 0:
            phase["gap"] = patch["gap"]
        if "fingers" in phase:
            phase["fingers"][1] = patch["brace"]
    return spec


def diagnose(verdict, spec, log):
    m = verdict["metrics"]
    compact = {
        k: round(m[k], 5)
        for k in (
            "both_contact_fraction",
            "both_digit_fraction",
            "contact_slip_m",
            "peak_object_tilt_deg",
            "final_lift_m",
            "normal_left_N",
            "normal_right_N",
            "max_depth_m",
            "wrist_mean_error_m",
        )
    }
    return dict(parameters=read_triple(spec), failed=verdict["failed"], metrics=compact)


def adapt(plan, dest, budget=4):
    w = World(plan["scene"])
    q = w.initial.copy()
    spec = plan
    history = []
    prompt = (ROOT / "prompts/patch.txt").read_text()
    with Camera(w.scene, 512, 384) as cam:
        for i in range(budget + 1):
            folder = dest / f"outer_{i:02}"
            folder.mkdir(parents=True, exist_ok=True)
            if i:
                image = folder / "observation.png"
                cam.render(q, close=True, distance=1.35, az=117).save(image)
                obs = dict(
                    task="Maintain a two-hand side grip and lift the box by 26 cm.",
                    probe=probe(w),
                    goal=plan["goal"],
                    prior_trials=history,
                )
                try:
                    if (folder / "raw.txt").exists():
                        edit = json.loads((folder / "raw.txt").read_text())
                    else:
                        edit = ask(prompt, obs, image, folder)
                    if any(edit == r.get("parameters") for r in history):
                        raise ValueError(f"Refusing repeated parameters {edit}")
                    spec = patch(plan, edit)
                except (ValueError, KeyError, TypeError) as e:
                    history.append(dict(error=str(e)))
                    save(dest / "history.json", history)
                    continue
            cmd, log, v, inner = attempt(w, spec, folder)
            history.append(diagnose(v, spec, log))
            save(dest / "history.json", history)
            save(folder / "trials.json", inner)
            if v["passed"]:
                accept(dest, spec, cmd, log, v)
                return dict(passed=True, revisions=i)
            k = int(np.argmin(abs(cmd.time - v["metrics"]["tilt_peak_time_s"])))
            start = int(np.ceil(cmd.phases["lift"][0] * 500))
            missing = np.where(~(log["finger_mask"][start:] > 0).all(axis=1))[0]
            if len(missing):
                k = (start + missing[len(missing) // 2]) // 10
            q = log["qpos"][k]
    return dict(passed=False, revisions=budget, failures=history[-1].get("failed", ["compile_error"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/transfer")
    args = parser.parse_args()
    spec = json.loads((ROOT / "results/vlm_lift/accepted/plan.json").read_text())
    cases = json.loads((ROOT / "results/benchmark/records.json").read_text())
    results = {}
    for case in cases:
        if case["trials"][-1]["passed"]:
            continue
        name = case["name"]
        print(name, flush=True)
        dest = args.output / name
        results[name] = adapt(modify(spec, case), dest, args.budget)
        save(args.output / "summary.json", results)
        print(results[name], flush=True)


if __name__ == "__main__":
    main()
