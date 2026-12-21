"""Compare checkpoints using the same uncorrected six-point VLM program."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from s2b.agent import save
from s2b.model import ROOT, World
from s2b.plan import compile_plan
from s2b.policy import Policy
from s2b.sim import run
from s2b.verify import evaluate, ilc_update


def check(arg):
    deploy, path, mode = arg
    spec = json.loads(path.read_text())
    w = World(spec["scene"], deploy=deploy)
    if mode == "hold" and not Policy(w).has_hold:
        return None
    if mode == "hold":
        for ph in spec["phases"]:
            if ph.get("gap", 1) < 0:
                ph["hold"] = 1
    cmd = base = compile_plan(w, spec)
    cases = []
    for i in range(5):
        log = run(w, cmd, spec["target"])
        r = evaluate(log, cmd, spec)
        m = r["metrics"]
        cases.append(dict(inner=i, passed=r["passed"], failed=r["failed"], metrics=m))
        if r["passed"] or set(r["failed"]) - {
            "lift_error_m",
            "steady_range_m",
            "min_held_lift_m",
            "final_speed_m_s",
        }:
            break
        cmd = ilc_update(base, cmd, log, spec)
    return dict(checkpoint=str(deploy.relative_to(ROOT)), mode=mode, trials=cases)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("deploy", nargs="+", type=Path)
    p.add_argument("--plan", type=Path, default=ROOT / "results/g1_vlm_lift/accepted/plan.json")
    p.add_argument("--output", type=Path, default=ROOT / "training/eval/transfer.json")
    a = p.parse_args()
    todo = [(d.resolve(), a.plan, mode) for d in a.deploy for mode in ("base", "hold")]
    with ProcessPoolExecutor(min(12, len(todo))) as pool:
        rows = [x for x in pool.map(check, todo) if x]
    for row in rows:
        t = row["trials"][-1]
        m = t["metrics"]
        print(
            row["checkpoint"],
            row["mode"],
            t["inner"],
            [
                round(m[k] * s, 2)
                for k, s in (
                    ("final_lift_m", 1000),
                    ("peak_object_tilt_deg", 1),
                    ("contact_slip_m", 1000),
                    ("wrist_mean_error_m", 1000),
                    ("feet_peak_error_m", 1000),
                    ("normal_left_N", 1),
                    ("normal_right_N", 1),
                )
            ],
            t["failed"],
        )
    save(a.output, rows)


if __name__ == "__main__":
    main()
