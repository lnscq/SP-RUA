"""Paired, deterministic perturbations of a frozen VLM program. No model calls."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from s2b.agent import save
from s2b.curves import degrees, quat
from s2b.model import ROOT, World
from s2b.plan import compile_plan
from s2b.sim import run
from s2b.verify import evaluate, ilc_update

SEED = 261209664
METRICS = (
    "final_lift_m",
    "lift_error_m",
    "peak_object_tilt_deg",
    "contact_slip_m",
    "both_contact_fraction",
    "both_digit_fraction",
    "com_margin_min_m",
    "max_depth_m",
    "min_pelvis_z_m",
    "wrist_mean_error_m",
    "clear_of_support_s",
)
CONTINUOUS = {"lift_error_m", "min_held_lift_m", "steady_range_m", "final_speed_m_s"}


def cases(n):
    yield dict(name="nominal", mass=1.0)
    for mass in [0.25, 0.5, 0.75, 1.25, 1.5, 2.0]:
        yield dict(name=f"mass_{mass}", mass=mass)
    rng = np.random.default_rng(SEED)
    for i in range(n):
        v = rng.uniform(
            [0.6, -0.02, -0.012, -0.025, -0.01, -5.0], [1.5, 0.02, 0.012, 0.025, 0.01, 5.0]
        ).round(5)
        yield dict(name=f"mixed_{i:02}", **dict(zip(("mass", "dx", "dy", "dz", "dwidth", "yaw"), v)))


def modify(spec, case):
    spec = deepcopy(spec)
    box, table = (spec["scene"]["objects"][k] for k in ("box", "platform"))
    box["mass"] = case["mass"]
    for obj in (box, table):
        obj["xyz"][0] += case.get("dx", 0.0)
        obj["xyz"][1] += case.get("dy", 0.0)
    box["size"][1] += case.get("dwidth", 0.0)
    box["quat"] = quat(degrees([0, 0, case.get("yaw", 0.0)])).tolist()
    box["xyz"][2] += case.get("dz", 0.0)
    table["xyz"][2] += case.get("dz", 0.0) / 2
    table["size"][2] += case.get("dz", 0.0) / 2
    return spec


def trial(args):
    plan, case = args
    spec = modify(plan, case)
    w = World(spec["scene"])
    base = cmd = compile_plan(w, spec)
    rows = []
    for j in range(5):
        o = run(w, cmd, spec["target"])
        verdict = evaluate(o, cmd, spec)
        rows.append(
            dict(
                inner=j,
                passed=verdict["passed"],
                failed=verdict["failed"],
                **{k: verdict["metrics"][k] for k in METRICS},
            )
        )
        if verdict["passed"] or set(verdict["failed"]) - CONTINUOUS:
            break
        if j < 4:
            cmd = ilc_update(base, cmd, o, spec)
    return {**case, "trials": rows}


def run_all(plan, out, n=24, workers=6):
    out.mkdir(parents=True, exist_ok=True)
    items = list(cases(n))
    save(out / "cases.json", items)
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(trial, [(plan, c) for c in items]))
    save(out / "records.json", data)
    summary = {}
    with (out / "metrics.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name",
                "mass",
                "dx",
                "dy",
                "dz",
                "dwidth",
                "yaw",
                "inner",
                "passed",
                "failed",
                *METRICS,
            ],
        )
        writer.writeheader()
        for item in data:
            for row in item["trials"]:
                writer.writerow(
                    {
                        **{k: v for k, v in item.items() if k != "trials"},
                        **row,
                        "failed": "|".join(row["failed"]),
                    }
                )
    for group, rows in (("mass_including_nominal", data[:7]), ("mixed", data[7:])):
        if not rows:
            continue
        summary[group] = dict(
            n=len(rows),
            before=sum(r["trials"][0]["passed"] for r in rows),
            after=sum(r["trials"][-1]["passed"] for r in rows),
            max_corrections=max(len(r["trials"]) - 1 for r in rows),
            failures={
                r["name"]: r["trials"][-1]["failed"] for r in rows if not r["trials"][-1]["passed"]
            },
        )
    save(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, default=ROOT / "results/vlm_lift/accepted/plan.json")
    ap.add_argument("--output", type=Path, default=ROOT / "results/benchmark")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    run_all(json.loads(args.plan.read_text()), args.output, args.n, args.workers)
