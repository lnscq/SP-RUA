"""Paired validation on existing training splits only. Never select a run by its outcome."""

import argparse
import json
from hashlib import sha256

from s2b.agent import save
from s2b.experience import resets
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read
from scripts.subgoal_live import LOCK, STORE, run

# This schedule is evaluation metadata. None of these names or interventions enter the agent.
CONTROL = (
    "Upper-Body-Manipulation/task4",
    "Upper-Body-Manipulation/task6",
    "Postural-Adaptation/task2",
    "Postural-Adaptation/task3",
)
STRESS = {
    "left": (0.0, 0.08),
    "right": (0.0, -0.08),
    "away": (0.075, 0.0),
    "near": (-0.075, 0.0),
    "diagonal_a": (0.05, 0.05),
    "diagonal_b": (-0.05, -0.05),
}
MODES = ("v2", "geometry", "agent")


def schedule():
    groups = resets.index()
    rows = []

    def add(suite, offset, task):
        for n in groups[task]["validation"]:
            rows.append(
                {
                    "case": suite + "/" + f"{n:06d}",
                    "id": n,
                    "suite": suite,
                    "offset": list(offset),
                    "task": task,
                }
            )

    for name in sorted(groups):
        if name.startswith("Long-Horizon-Execution/"):
            add("long", (0.0, 0.0), name)
    for name in CONTROL:
        add("control", (0.0, 0.0), name)
    for key, offset in STRESS.items():
        add(key, offset, CONTROL[0])
    assert len(rows) == len({row["case"] for row in rows}) == 48
    return rows


def sources(mode):
    paths = [
        ROOT / "scripts/subgoal_live.py",
        ROOT / "scripts/subgoal_eval.py",
        ROOT / "scripts/experience_live.py",
        ROOT / "scripts/experience_upstream.py",
        ROOT / "experience/upstream.json",
        LOCK / "relative.json",
        LOCK / "manifest.json",
        ROOT / "data/rua_v2/split.json",
        ROOT / "s2b/agent.py",
    ]
    for namespace in ("experience", "onboard", "locoman", "rua"):
        paths += sorted((ROOT / "s2b" / namespace).glob("*.py"))
    if mode != "v2":
        paths += sorted((ROOT / "s2b/subgoal").glob("*.py"))
    return {str(p.relative_to(ROOT)): checksum(p) for p in paths}


def freeze(dest, mode):
    meta = {"mode": mode, "sources": sources(mode), "jobs": schedule()}
    key = sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    manifest = dest / (mode + ".json")
    if manifest.exists():
        if read(manifest) != meta:
            raise ValueError(f"mismatched source hash or schedule for {mode}")
    else:
        save(manifest, meta)
    print("frozen", mode, key, flush=True)
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--mode", nargs="+", choices=MODES, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--port", type=int, default=18700)
    p.add_argument("--freeze-only", action="store_true")
    args = p.parse_args()
    dest = STORE / args.group
    if not dest.resolve().is_relative_to(STORE.resolve()) or not 0 <= args.shard < args.shards:
        raise ValueError("bad output or partition")
    locks = {mode: freeze(dest, mode) for mode in args.mode}
    if args.freeze_only:
        return
    for row in schedule()[args.shard :: args.shards]:
        for mode in args.mode:
            folder = dest / (row["case"] + "_" + mode)
            if (folder / "complete.json").is_file():
                if read(folder / "run_lock.json") != {"hash": locks[mode], "row": row}:
                    raise ValueError(f"lock mismatch {folder}")
                continue
            if folder.exists():
                raise ValueError(f"incomplete run, retain for diagnosis {folder}")
            run(row["id"], folder, mode, row["offset"], args.port)
            save(folder / "run_lock.json", {"hash": locks[mode], "row": row})


if __name__ == "__main__":
    main()
