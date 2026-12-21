"""Practice with no checker. Judging is a separate, post-freeze command."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from s2b.onboard.repertoire import alternatives, proposals, share_prefix
from s2b.onboard.skills import signature

from .practice import baseline, expected, trial
from .scene import TASKS


def read(path):
    return json.loads(path.read_text())


def jobs_for(root, task, number, n, seed):
    src = root / "input" / task
    if not number:
        return [baseline(root, task, "first")]
    instruction = read(src / "observation.json")["instruction"]
    features = read(root / "vision" / task / "features.json")
    branches = alternatives(features, instruction)
    samples = expected(src)
    jobs = []
    for i, feat in enumerate(branches):
        key = signature(feat)
        history = {} if number == 1 else read(root / f"round_{number - 1:02d}" / "history.json")
        candidates = proposals(
            feat, n, seed + number * 101 + 17 * i, history.get(key, []), share_prefix(feat, history)
        )
        for j, weights in enumerate(candidates):
            dst = root / f"round_{number:02d}" / key / f"{j:03d}"
            jobs.append((task, "scene_10", "native", dst, feat, weights, samples, True, False))
    return jobs


def completed(job):
    dest = job[3]
    if not dest.exists():
        return False
    if not any(dest.iterdir()):
        dest.rmdir()
        return False
    if not (dest / "environment.json").is_file():
        raise RuntimeError(f"incomplete output {dest}")
    previous = read(dest / "motion.json")
    if previous["weights"] != job[5] or previous["features"] != job[4]:
        raise ValueError(f"would mix different experiments in {dest}")
    return True


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--round", type=int, required=True)
    a.add_argument("--n", type=int, default=12)
    a.add_argument("--seed", type=int, default=8137)
    a.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    a.add_argument("--workers", type=int, default=12)
    opt = a.parse_args()
    todo = []
    for task in opt.tasks:
        todo.extend(jobs_for(opt.root, task, opt.round, opt.n, opt.seed))
    todo = [job for job in todo if not completed(job)]
    if not todo:
        return
    start = time.monotonic()
    with ProcessPoolExecutor(min(len(todo), opt.workers)) as pool:
        for job, result in zip(todo, pool.map(trial, todo), strict=True):
            print(job[3], round(time.monotonic() - start, 1), result, flush=True)


if __name__ == "__main__":
    main()
