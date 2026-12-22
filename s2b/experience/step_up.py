"""Separate the penultimate standing pose from the final foot contact on a small pad."""

import argparse

import numpy as np
from scipy.stats import qmc

from s2b.agent import save
from s2b.onboard.reflect import read

from .bilateral import coerce
from .footwork import table, trial
from .practice import parallel
from .resets import TRAIN, ids


def options(n):
    for j, x in enumerate(qmc.LatinHypercube(d=10, seed=332905).random(n)):
        z = x * 2 - 1 if j >= 4 else np.zeros_like(x)
        yield coerce(
            dict(
                lead=1 if j % 2 == 0 else -1,
                step=0.128,
                period=1.08 + 0.17 * z[0],
                tau=0.253 + 0.029 * z[1],
                support=0.953 + 0.036 * z[2],
                shape=0.286 + 0.045 * z[3],
                margin=0.02,
                clearance=0.106 + 0.051 * z[4],
                advance=0.019 + 0.036 * z[5],
                push=6.0,
                contact=0.009,
                compensate=0.066 + 0.038 * z[6] if j >= 4 else (0.041 if j < 2 else 0.084),
                lane=0.129 + 0.044 * z[7],
                isolate=0.275 + 0.056 * z[8],
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--count", type=int, default=14)
    a = p.parse_args()
    out = TRAIN / "pedal"
    rows = [
        r
        for r in read(TRAIN / "footwork.json")
        if "f" in r and r["v"] == 0 and r["op"] == "tread" and r["i"] in ids("train")
    ]
    jobs = [(out, r, j, k) for j, k in enumerate(options(a.count)) for r in rows]
    result = parallel(trial, jobs, a.workers)
    table(result)
    save(out / "summary.json", result)
