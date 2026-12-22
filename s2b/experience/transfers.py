"""Cross-start refinement after the grasp and timing ablations."""

import argparse

import numpy as np
from scipy.stats import qmc

from s2b.agent import save
from s2b.onboard.reflect import read

from .picking import eligible, trial
from .practice import parallel
from .resets import TRAIN


def rankings(records):
    options = {}
    for g in sorted({r["group"] for r in records}):
        subset = [r for r in records if r["group"] == g]
        scores = []
        for j in sorted({r["candidate"] for r in subset}):
            values = [r for r in subset if r["candidate"] == j]
            assert all(r["params"] == values[0]["params"] for r in values)
            vals = [r.get("reward", r["quality"]) for r in values]
            scores.append(
                dict(
                    candidate=j,
                    total=len(vals),
                    grips=sum(r["held"] > 0.8 for r in values),
                    quality=float(0.84 * np.mean(vals) + 0.16 * np.percentile(vals, 20)),
                    params=values[0]["params"],
                )
            )
        options[g] = sorted(scores, key=lambda q: -q["quality"])
    return options


def turn_probes(n):
    unit = qmc.LatinHypercube(d=10, seed=5320).random(n)
    for j, vec in enumerate(unit):
        x = vec * 2 - 1
        if j < 3:
            x *= 0.0
        yield dict(
            pace=1.29 + 0.11 * x[0],
            stand=-0.006 + 0.049 * x[1],
            spacing=-0.05 + 0.064 * x[2],
            heading=0.16 + 0.34 * x[3],
            dx=0.032 + 0.04 * x[4],
            dy=-0.023 + 0.04 * x[5],
            dz=0.027 + 0.019 * x[6],
            bend=5 + 9 * x[7],
            opp=1.09 + 0.21 * x[8],
            gain=1.0 if j == 0 else 0.57 if j == 1 else 0 if j % 4 == 2 else 0.85 + 0.3 * x[9],
            cap=0.118,
            dwell=2.33,
            hand=-1 if j % 5 != 4 else 1,
        )


def placement_probes(k, typ, n):
    unit = qmc.LatinHypercube(d=9, seed=931).random(n)
    for j, v in enumerate(unit):
        if j == 0:
            yield dict(k, deposit=0.84, vertical=1.0, gap_z=0.015)
            continue
        if j == 1:
            yield dict(k, deposit=1.0, vertical=1.2, stagger=12, gap_z=0.009)
            continue
        if j == 2:
            yield dict(k, deposit=0.95, vertical=0.22, gap_z=0.008, stagger=6)
            continue
        x = v * 2 - 1
        yield dict(
            k,
            deposit=0.87 + 0.38 * x[0],
            vertical=0.79 + 0.59 * x[1],
            gap_z=0.014 + 0.024 * x[2],
            place_x=0.022 + 0.047 * x[3],
            place_z=0.028 * x[4],
            stagger=int(9 + 8 * x[5]),
            xy=0.9 + 0.6 * x[6],
            rise=0.014 * x[7],
            grip_x=0.008 * x[8],
        )


def jobs(typ, n, out):
    samples = list(eligible(groups=[typ]))
    if typ == "turn":
        opts = turn_probes(n)
    else:
        top = rankings(read(TRAIN / "hold/summary.json"))[typ][0]["params"]
        opts = placement_probes(top, typ, n)
    for j, k in enumerate(opts):
        params = {name: round(float(v), 6) if not isinstance(v, int) else v for name, v in k.items()}
        for i, f in samples:
            yield out, i, j + 6, f, params


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=34)
    p.add_argument("--dest", default="transport")
    p.add_argument("--counts", nargs="+", type=int, default=[34, 13, 13, 6])
    p.add_argument("--types", nargs="+", default=["turn", "raise", "lower", "near"])
    opt = p.parse_args()
    dst = TRAIN / opt.dest
    plans = {g: list(jobs(g, n, dst)) for g, n in zip(opt.types, opt.counts, strict=True)}
    queue = [
        plans[key][j] for j in range(max(map(len, plans.values()))) for key in plans if j < len(plans[key])
    ]
    rows = parallel(trial, queue, opt.workers)
    save(dst / "summary.json", rows)
    for name, options in rankings(rows).items():
        print(name, options[:2], flush=True)
