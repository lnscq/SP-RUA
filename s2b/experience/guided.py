"""Evaluate confidence checks for a single shared approach across every compact object."""

import argparse

import numpy as np
from scipy.stats import qmc

from s2b.agent import save
from s2b.onboard.reflect import read

from .bilateral import coerce
from .deposit import evaluate
from .picking import eligible, trial
from .practice import parallel
from .resets import TRAIN, ids
from .shifts import offset


def configs(n):
    for j, x in enumerate(qmc.LatinHypercube(d=13, seed=52971).random(n)):
        z = x * 2 - 1 if j >= 4 else np.zeros_like(x)
        k = dict(
            guided=True,
            portable=True,
            adaptive_level=True,
            gain=0.91 + 0.17 * z[0],
            trust=0.75 + 0.29 * z[1],
            sight=0.69 + 0.3 * z[2],
            lat_cap=0.027 + 0.024 * z[3],
            min_score=0.716,
            lat_gain=0.68 + 0.31 * z[4],
            z_gain=0.77 + 0.23 * z[5],
            grip_x=0.009 * z[6],
            grip_y=0.003 + 0.011 * z[7],
            grip_z=-0.005 + 0.009 * z[8],
            outside=0.01,
            settle=0.53,
            fine=0.5 + 0.41 * z[9],
            opp=1.13 + 0.10 * z[10],
            dx=0.012 * z[11],
            dz=0.01,
            stand=0.0,
            spacing=0.017 * z[12],
            cap=0.106,
            dwell=2.42,
            arc=48.0,
            roll=9,
            lean=0.024,
            wrist_turn=60.0,
            bow_down=17.0,
            deposit=0.87,
            place_x=0.035,
            place_z=-0.005,
            vertical=0.72,
            release_opp=0.4,
            delay=j % 3 == 2,
            stagger=4,
            gap_z=0.014,
            clear_y=0.021,
            clear_z=0.032,
        )
        if j == 1:
            k.update(sight=0.0, fine=0.0)
        if j == 2:
            k.update(fine=0.0)
        if j == 3:
            k.update(sight=1.0, min_score=0.59, lat_cap=0.058, lat_gain=1.0)
        yield coerce(k)


def apply(out, i, v, j, f, k):
    dst = out if not v else out / f"shift{v}"
    trial(dst, i, j, f, k, perturb=offset(i, v) if v else None)
    q = evaluate(dst / f"{i:06d}" / f"{j:04d}", v)
    return dict(q, variation=v)


def jobs(out, candidates, base=True, part="train", variants=(0,)):
    if base:
        cases = [(i, 0, f) for i, f in eligible(part)]
    else:
        cases = [
            (r["i"], r["v"], dict(r["features"], reach_class="hand"))
            for r in read(TRAIN / "perception.json")
            if r["op"] in ("pinch", "covered") and r["i"] in ids(part) and r["v"] in variants
        ]
    for j, k in enumerate(candidates):
        for i, v, f in cases:
            yield out, i, v, j, f, k


def report(results):
    for j in sorted({r["candidate"] for r in results}):
        rows = [r for r in results if r["candidate"] == j]
        print(
            j,
            sum(r["held"] > 0.8 for r in rows),
            len(rows),
            round(np.mean([r["reward"] for r in rows]), 3),
            {
                g: sum(r["held"] > 0.8 for r in rows if r["group"] == g)
                for g in sorted({r["group"] for r in rows})
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--dest", default="guided")
    p.add_argument("--count", type=int, default=12)
    a = p.parse_args()
    dst = TRAIN / a.dest
    results = parallel(apply, jobs(dst, list(configs(a.count))), a.workers)
    save(dst / "deposits.json", results)
    report(results)
