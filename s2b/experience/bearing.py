"""Stress-test transport with a common O6 preload, direction changes and arm stabilization."""

import argparse

import numpy as np
from scipy.stats import qmc

from s2b.agent import save

from .bilateral import coerce
from .convey import assess, configurations, jobs, totals
from .practice import parallel
from .resets import TRAIN
from .shifts import training_starts


def options(n):
    prior = configurations()
    for j, x in enumerate(qmc.LatinHypercube(d=13, seed=91307).random(n)):
        z = x * 2 - 1 if j > 1 else np.zeros_like(x)
        k = prior[[7, 4, 1, 0][j % 4]]
        yield coerce(
            dict(
                k,
                smooth=0.91 + 0.49 * z[0],
                curl_move=0.38 + 0.24 * z[1],
                balance_gain=0.97 + 0.73 * z[2],
                carry_height=-0.046 + 0.057 * z[3],
                level_gain=0.90 + 0.30 * z[4],
                step=0.098 + 0.023 * z[5],
                period=0.601 + 0.102 * z[6],
                tau=0.258 + 0.038 * z[7],
                rise=0.04 + 0.009 * z[8],
                buffer=0.045 + 0.067 * z[9],
                squeeze=-0.026 + 0.022 * z[10],
                retract=0.023 + 0.052 * z[11],
                turn=0.89 + 0.16 * z[12],
            )
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--workers", type=int, default=20)
    a.add_argument("--dest", default="bearing")
    a.add_argument("--count", type=int, default=14)
    p = a.parse_args()
    dst = TRAIN / p.dest
    cases = set(training_starts())
    todo = [r for r in jobs(dst, list(options(p.count))) if r[1] in cases]
    rows = parallel(assess, todo, p.workers)
    save(dst / "summary.json", rows)
    totals(rows)
