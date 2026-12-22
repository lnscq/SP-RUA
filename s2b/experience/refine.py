"""Refine actions in local parameter neighborhoods and rank common solutions on multiple starts."""

import argparse

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from .manipulate import KEYS, ROOT, run_trial
from .outcomes import aggregate, assess
from .practice import parallel
from .resets import TRAIN, ids

NEXT = TRAIN / "access"


def candidates(previous, op, count, seed):
    ranked = previous[op]
    names = KEYS[op].split()
    rng = np.random.default_rng(seed)
    a = np.array([[row["parameters"][k] for k in names] for row in ranked[:4]])
    for j in range(count):
        noise = rng.normal(size=len(names))
        # Include a wider search and a finer neighborhood, never interpolate across hands.
        if j % 4 == 0:
            pos = a[j // 4 % 3].copy()
            step = 0.225
        else:
            pos = a[0].copy()
            step = 0.045 if j % 4 == 1 else 0.145
        if op == "draw":
            step *= 0.6
        pos[1:] += step * noise[1:]
        yield dict(zip(names, np.clip(pos, -1, 1).round(6).tolist(), strict=True))


def trials(ops, n):
    groups = [
        r
        for r in read(TRAIN / "hardware.json")
        if r.get("features") and r["i"] in ids("train") and r["op"] in ops
    ]
    table = read(ROOT / "summary.json")["choices"]
    params = {op: list(candidates(table, op, n, 771 + list(KEYS).index(op))) for op in ops}
    for j in range(n):
        for row in groups:
            yield NEXT, row, 12 + j, params[row["op"]][j]


def run(root, row, j, k):
    i, op, _ = run_trial(root, row, j, k)
    d = root / op / f"{i:06d}" / f"{j:04d}"
    value = assess(d)
    save(d / "quality.json", value)
    return value


def merge(values):
    old = read(ROOT / "summary.json")["trials"]
    choices = aggregate(old + values)
    for name, table in choices.items():
        print(
            name,
            len(table),
            table[0]["candidate"],
            round(table[0]["quality"], 4),
            np.round(table[0]["values"], 2),
            flush=True,
        )
    save(NEXT / "summary.json", dict(choices=choices, trials=values))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--programs", nargs="+", default=["press", "strike", "draw"], choices=KEYS)
    a = p.parse_args()
    values = parallel(run, list(trials(a.programs, a.count)), a.workers)
    merge(values)
