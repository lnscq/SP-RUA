"""Probe promising entries on two additional practice viewpoints before freezing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from s2b.agent import save
from s2b.onboard.evidence import Evidence
from s2b.onboard.memory import select, sha, shortlist
from s2b.onboard.reflect import read, source_map
from s2b.onboard.repertoire import alternatives
from s2b.onboard.skills import signature

from .explore import completed
from .placement import PRACTICE
from .practice import expected, trial


def work(job):
    if not completed(job):
        trial(job)
    folder = job[3]
    return Evidence(folder, folder.parents[2] / "input" / job[0] / "rgb_0000.png").evaluate()


def compare(root, pose, short, sources, workers):
    base = root / pose
    jobs = []
    keys = []
    record = {k: [dict(reward=0.0, signals={"no_match": True}) for _ in rows] for k, rows in short.items()}
    for key, rows in short.items():
        task = sources[key]["src"]
        if not (base / "vision" / task / "features.json").exists():
            continue
        features = read(base / "vision" / task / "features.json")
        inputs = expected(base / "input" / task)
        options = alternatives(features, sources[key]["instruction"])
        for feat in options:
            if signature(feat) != key:
                continue
            for i, s in enumerate(rows):
                path = base / "validate" / key / f"{i:03d}"
                jobs.append((task, "scene_10", "native", path, feat, s["weights"], inputs, True, False, pose))
                keys.append((key, i))
    with ProcessPoolExecutor(workers) as pool:
        for (key, i), row in zip(keys, pool.map(work, jobs), strict=True):
            record[key][i] = row
            print(pose, key, i, row["reward"], flush=True)
    save(base / "validate" / "evidence.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument(
        "--poses", nargs="+", choices=[p for p in PRACTICE if p != "home"], default=["near_l", "near_r"]
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=8)
    opt = p.parse_args()
    root = opt.root
    src = root / "train"
    sources = source_map(src)
    history = read(src / f"round_{opt.round:02d}" / "history.json")
    short = shortlist(history, opt.limit)
    save(src / "shortlist.json", short)
    checks = [compare(root, pose, short, sources, opt.workers) for pose in opt.poses]
    if len(set(opt.poses)) > 1:
        memory, metadata = select(sources, short, checks)
        metadata.update(views=["home", *opt.poses], history_sha256=sha(history), memory_sha256=sha(memory))
        save(src / "selection.json", metadata)
        save(src / "memory.json", memory)
        print(metadata["choices"])


if __name__ == "__main__":
    main()
