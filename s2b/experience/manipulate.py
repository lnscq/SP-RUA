"""Training trials for mechanically distinct reusable interactions, without task criteria."""

import argparse

from scipy.stats import qmc

from s2b.agent import save
from s2b.onboard.reflect import read

from .ground import V1
from .hardware import command
from .practice import execute, parallel
from .resets import TRAIN, ids

KEYS = dict(
    draw="arm reach along side depth roll pitch travel bend",
    strike="arm travel side stride rise pitch",
    press="arm distance stance depth side roll pitch travel bend",
    swing="arm distance stance depth side twist height bend travel curl",
)
ROOT = TRAIN / "mechanism"


def samples(op, n=10):
    names = KEYS[op].split()
    rows = qmc.LatinHypercube(d=len(names), seed=909431 + len(names) * 13).random(n)
    if op == "draw":
        rows = 0.5 + (rows - 0.5) * 0.44
    for h in [1, -1]:
        yield dict(dict.fromkeys(names, 0.0), arm=float(h))
    for vector in rows:
        a = 2 * vector - 1
        a[0] = 1 if a[0] > 0 else -1
        yield dict(zip(names, a.round(6).tolist(), strict=True))


def observations(kind, cmd):
    n = len(cmd.ref)
    looks = {round(v[1] * 50) for v in cmd.phases.values()}
    if kind == "strike":
        looks.update(range(n // 3, n, 9))
    if kind == "press":
        begin, end = map(lambda t: round(t * 50), cmd.phases["drive"])
        looks.update(range(begin, end, 44))
    return looks


def run_trial(root, row, j, k):
    op = row["op"]
    i = row["i"]
    dst = root / op / f"{i:06d}" / f"{j:04d}"
    if (dst / "experience.json").is_file():
        rec = read(dst / "experience.json")
        assert rec["params"] == k and rec["features"] == row["features"]
        return rec["episode"], op, j
    cmd = command(op, row["features"], k, read(V1 / "relative.json"))
    looks = observations(op, cmd)
    signal = execute(i, cmd, dst, looks=looks, ticks=len(cmd.ref) + 12)
    rec = dict(
        episode=i,
        operation=op,
        candidate=j,
        params=k,
        features=row["features"],
        min_z=float(signal["poses"][:, 0, 2].min()),
    )
    save(dst / "experience.json", rec)
    return i, op, j


def jobs(which, n):
    rows = [
        r
        for r in read(TRAIN / "hardware.json")
        if r["i"] in ids("train") and r["op"] in which and "features" in r
    ]
    for j in range(n + 2):
        for row in rows:
            yield ROOT, row, j, list(samples(row["op"], n))[j]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--programs", nargs="+", choices=KEYS, default=list(KEYS))
    p.add_argument("--count", type=int, default=10)
    opt = p.parse_args()
    parallel(run_trial, list(jobs(opt.programs, opt.count)), opt.workers)
