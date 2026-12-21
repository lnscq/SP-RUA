"""Run the five saved Qwen-generated symbolic programs without starting a VLM."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from s2b.agent import save
from s2b.model import ROOT
from .episode import Driver, save_run
from .library import expand, LIBRARY
from .live import DATA, sha
from .motion import compile_phases
from .scene import TASKS, load, DEFAULT


def evaluate(job):
    task, tracker, dst = job
    w = load(task, tracker=tracker)
    source = ROOT / "examples/locoman" / (task + ".json")
    library = LIBRARY / (task + ".json")
    actions = json.loads(source.read_text())
    lib = json.loads(library.read_text())
    if lib["task"] != task or lib["scope"] != w.scene["locoman"]["scene"]:
        raise ValueError("These poses were calibrated on scene_10")
    phases = expand(actions, lib["actions"])
    cmd = compile_phases(w, phases)
    log, r = Driver(w).run(cmd)
    save_run(dst, cmd, log, r)
    save(
        dst / "plan.json",
        dict(
            source="archived Qwen program with human contact hints",
            symbolic=actions,
            library_sha256=sha(library),
            scene=w.scene,
            tracker_sha256=sha(w.deploy.with_suffix(".onnx")),
            program=dict(phases=phases),
        ),
    )
    return dict(
        status=r["status"],
        steps=r["criteria"]["completed_atomic_steps"],
        score=r["normalized_score"],
        first_success_s=r["first_success_s"],
        duration_s=r["sim_seconds"],
        reason=r["reason"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--out", type=Path, default=DATA / "examples")
    parser.add_argument("--tracker", default=DEFAULT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if any((args.out / k).exists() for k in args.tasks):
        parser.error("Choose a new output directory to preserve previous runs")
    jobs = [(k, args.tracker, args.out / k) for k in args.tasks]
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        rows = dict(zip(args.tasks, pool.map(evaluate, jobs)))
    save(args.out / "summary.json", rows)
    print(json.dumps(rows, indent=2))
    return 0 if all(r["status"] == "success" for r in rows.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
