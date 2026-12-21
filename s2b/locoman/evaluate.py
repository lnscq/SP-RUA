"""Run a predeclared matrix with locked memories. No judge is called here."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from s2b.agent import save
from s2b.onboard.memory import decide
from s2b.onboard.reflect import read
from s2b.onboard.skills import compile_skill

from .explore import completed
from .freeze import VARIANTS, VIEWS, checksum, verify
from .practice import expected, trial
from .scene import TASKS


def plan(src, task, library):
    packet = read(src / "input" / task / "observation.json")
    p = src / "vision" / task
    if not (p / "features.json").exists():
        if not (p / "error.json").exists():
            raise FileNotFoundError("finish perception before evaluation")
        return [], {}, False, read(p / "error.json")["error"]
    features = read(p / "features.json")
    try:
        feats, weights, hit = decide(features, packet["instruction"], library)
        compile_skill(feats, weights)
    except (ValueError, KeyError, IndexError, FloatingPointError) as exc:
        return [], {}, False, str(exc)
    return feats, weights, hit, None


def jobs(root, poses, libraries):
    for pose in poses:
        src = root / ("train" if pose == "home" else pose)
        for task in TASKS:
            inputs = expected(src / "input" / task)
            for tag in VARIANTS:
                features, weights, hit, error = plan(src, task, libraries[tag])
                dest = root / "evaluation" / pose / task / tag
                yield (
                    (task, "scene_10", "native", dest, features, weights, inputs, True, True, pose),
                    dict(retrieved=hit, planning_error=error, policy=tag, scan=inputs),
                )


def locked(job_pair):
    job, log = job_pair
    folder = job[3]
    if not completed(job):
        trial(job)
    prior = read(folder / "motion.json")
    if not prior["formal"] or prior["matched_frames"] != job[6]:
        raise ValueError("uncertified observation")
    save(folder / "decision.json", log)
    return str(folder)


FILES = ("motion.json", "decision.json", "sensed.npz", "encoders.npz", "archive.npz", "environment.json")


def seal_trials(root, libraries):
    index = {}
    for job, _ in jobs(root, VIEWS, libraries):
        dest = job[3]
        if not completed(job):
            raise ValueError(f"missing formal case {dest}")
        index[str(dest.relative_to(root))] = {k: checksum(dest / k) for k in FILES}
    save(
        root / "evaluation" / "sealed.json",
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            manifest=checksum(root / "freeze" / "manifest.json"),
            trials=index,
        ),
    )
    print("sealed", len(index), "control traces", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--poses", nargs="+", choices=VIEWS, default=list(VIEWS))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    if (a.root / "evaluation" / "sealed.json").exists():
        raise FileExistsError("evaluation sealed")
    libraries = verify(a.root)
    queue = list(jobs(a.root, a.poses, libraries))
    with ProcessPoolExecutor(a.workers) as pool:
        for folder in pool.map(locked, queue):
            print(folder, flush=True)
    if a.seal:
        seal_trials(a.root, libraries)


if __name__ == "__main__":
    main()
