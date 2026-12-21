"""Update an experience ledger exclusively from a sensor packet directory."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from s2b.agent import save

from .evidence import Evidence
from .reflect import cases, read
from .skills import settings, signature


def assess(payload):
    folder, initial = payload
    inputs = Evidence(folder, initial)
    features = inputs.features
    weights = inputs.motion["weights"]
    settings(features, weights)
    if inputs.motion["formal"]:
        raise ValueError("evaluation data must not enter practice")
    if not inputs.motion["verify"]:
        raise ValueError("unverified camera input")
    return signature(features), dict(weights=weights, **inputs.evaluate())


def update(root, number, workers=8):
    if number < 1:
        raise ValueError("start at round 1")
    hist = defaultdict(list)
    if number > 1:
        hist.update(read(root / f"round_{number - 1:02d}" / "history.json"))
    trials = []
    for j in [0, 1] if number == 1 else [number]:
        trials.extend(
            (folder, root / "input" / entry["src"] / "rgb_0000.png") for folder, entry in cases(root, j)
        )
    if not trials:
        raise ValueError("no attempts")
    with ProcessPoolExecutor(workers) as pool:
        for (p, _), (key, row) in zip(trials, pool.map(assess, trials), strict=True):
            row["trial"] = str(p.relative_to(root))
            hist[key].append(row)
    save(root / f"round_{number:02d}" / "history.json", hist)
    for key, entries in sorted(hist.items()):
        ranked = sorted(entries, key=lambda entry: -entry["reward"])
        print(
            key,
            len(entries),
            "best",
            ranked[0]["trial"],
            ranked[0]["reward"],
            "evidence >=0.8",
            sum(x["reward"] >= 0.8 for x in entries),
            flush=True,
        )
    return hist


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    opt = p.parse_args()
    update(opt.root, opt.round, opt.workers)


if __name__ == "__main__":
    main()
