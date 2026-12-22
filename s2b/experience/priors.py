"""Compress mechanical contact practice into coarse posture priors and test shifted approaches."""

import argparse

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from .ground import V1
from .hardware import command
from .manipulate import observations
from .outcomes import assess
from .practice import execute, parallel
from .resets import TRAIN, ids
from .shifts import offset

OUT = TRAIN / "development" / "priors"


def options(params):
    """Prefer neutral offsets. Quantize nonzero changes and compare to their shrunken values."""
    result = []
    for scale in (0.0, 0.5, 0.75, 1.0):
        k = {
            name: float(np.round(value * scale * 4) / 4) if name != "arm" else value
            for name, value in params.items()
        }
        if k not in result:
            result.append(k)
    return result


def jobs():
    choices = read(TRAIN / "development/hardware/summary.json")["choices"]
    rows = read(TRAIN / "perception.json")
    for key, rec in choices.items():
        for j, k in enumerate(options(rec["parameters"])):
            for row in rows:
                # Unshifted and new stances. Translating an environment with no free body gives no new trial.
                if row["op"] == key and (row["v"] != 1 or key == "strike"):
                    yield row, j, k


def trial(row, j, k):
    key = row["op"]
    i, v, f = row["i"], row["v"], row["features"]
    dst = OUT / key / f"shift{v}" / f"{i:06d}" / f"{j:04d}"
    if (dst / "experience.json").exists():
        rec = read(dst / "experience.json")
        assert rec["features"] == f and rec["params"] == k
    else:
        cmd = command(key, f, k, read(V1 / "relative.json"))
        signal = execute(
            i,
            cmd,
            dst,
            perturb=offset(i, v) if v else None,
            looks=observations(key, cmd),
            ticks=len(cmd.ref) + 12,
        )
        rec = dict(
            episode=i,
            variation=v,
            candidate=j,
            operation=key,
            features=f,
            params=k,
            min_z=float(signal["poses"][:, 0, 2].min()),
            duration=len(cmd.ref) / 50.0,
        )
        save(dst / "experience.json", rec)
    return dict(assess(dst), variation=v)


def select(data):
    train = set(ids("train"))
    records = {}
    for key in sorted({r["skill"] for r in data}):
        trials = [r for r in data if r["skill"] == key]
        options = []
        for j in sorted({r["candidate"] for r in trials}):
            group = [r for r in trials if r["candidate"] == j]
            parts = {}
            for item in group:
                tag = "shift" if item["variation"] else "train" if item["episode"] in train else "dev"
                parts.setdefault(tag, []).append(item["value"])
            means = [np.mean(items) for items in parts.values()]
            k = group[0]["parameters"]
            penalty = 0.045 * np.mean([abs(v) for key, v in k.items() if key != "arm"])
            score = float(0.68 * np.mean(means) + 0.32 * min(means) - penalty)
            options.append(dict(candidate=j, quality=score, params=k, parts=parts))
        # Retain the simpler profile if the observed difference is small.
        best = max(r["quality"] for r in options)
        chosen = next(r for r in options if r["quality"] >= best - 0.027)
        records[key] = dict(chosen=chosen, options=options, attempts=len(trials))
        print(
            key, [(r["candidate"], round(r["quality"], 3)) for r in options], chosen["candidate"], flush=True
        )
    return dict(mechanisms=records, trials=data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    data = parallel(trial, jobs(), a.workers)
    save(OUT / "summary.json", select(data))
