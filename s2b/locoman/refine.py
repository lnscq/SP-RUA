"""Spend another bounded practice budget only on skills that failed to repeat."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from s2b.agent import save
from s2b.onboard.memory import select, sha
from s2b.onboard.reflect import read, source_map
from s2b.onboard.repertoire import proposals

from .consolidate import work
from .practice import expected


def run(root, budget=2, count=16, workers=18, seed=5133):
    home = root / "train"
    meta = read(home / "selection.json")
    views = meta["views"]
    if views != ["home", "near_l", "near_r"]:
        raise ValueError("unrecognized practice views")
    bases = [home, root / "near_l", root / "near_r"]
    maps = [source_map(base) for base in bases]
    short = read(home / "shortlist.json")
    checks = [read(base / "validate" / "evidence.json") for base in bases[1:]]
    memory, table = select(maps[0], short, checks)
    if sha(memory) != meta["memory_sha256"]:
        raise ValueError("inconsistent starting memory")
    spent = 0
    for step in range(1, budget + 1):
        uncertain = [x["primitive"] for x in table["choices"] if min(x["evidence"]) < 0.8]
        print("revisit", uncertain, flush=True)
        if not uncertain:
            break
        for key in uncertain:
            if any(key not in src for src in maps):
                continue
            history = [
                dict(weights=short[key][r["index"]]["weights"], reward=r["confidence"])
                for r in table["candidates"]
                if r["primitive"] == key
            ]
            weights = proposals(maps[0][key]["features"], count, seed + step, history)
            jobs = []
            for i, weight in enumerate(weights):
                for base, pose, src in zip(bases, views, maps, strict=True):
                    task = src[key]["src"]
                    feat = src[key]["features"]
                    path = base / f"refine_{step:02d}" / key / f"{i:03d}"
                    jobs.append(
                        (
                            task,
                            "scene_10",
                            "native",
                            path,
                            feat,
                            weight,
                            expected(base / "input" / task),
                            True,
                            False,
                            pose,
                        )
                    )
            with ProcessPoolExecutor(workers) as pool:
                scores = list(pool.map(work, jobs))
            spent += len(scores)
            for i, weight in enumerate(weights):
                rows = scores[i * len(views) : (i + 1) * len(views)]
                short[key].append(dict(weights=weight, trial=f"refine_{step:02d}/{key}/{i:03d}", **rows[0]))
                for dest, output in zip(checks, rows[1:], strict=True):
                    dest[key].append(output)
                print(step, key, i, [row["reward"] for row in rows], flush=True)
        memory, table = select(maps[0], short, checks)
        print(table["choices"], flush=True)
    table.update(
        history_sha256=meta["history_sha256"],
        views=views,
        memory_sha256=sha(memory),
        extra_attempts=spent,
        seed=seed,
        count=count,
        budget=budget,
    )
    out = home / "consolidated"
    save(out / "selection.json", table)
    save(out / "shortlist.json", short)
    save(out / "checks.json", checks)
    save(out / "memory.json", memory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--budget", type=int, default=2)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--workers", type=int, default=18)
    opt = p.parse_args()
    run(opt.root, opt.budget, opt.n, opt.workers)


if __name__ == "__main__":
    main()
