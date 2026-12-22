"""One O6 contact law over different grasps, transfers, starting stances and support heights."""

import argparse

import numpy as np
from scipy.stats import qmc

from s2b.agent import save

from .bilateral import coerce
from .deposit import evaluate, stats
from .picking import eligible, trial
from .practice import parallel
from .resets import TRAIN


def candidates(n):
    # Share an entire profile across all workpieces. Values never depend on a task/scene key.
    for j, x in enumerate(qmc.LatinHypercube(d=14, seed=933).random(n)):
        z = x * 2 - 1 if j > 2 else np.zeros_like(x)
        k = dict(
            portable=True,
            arc=47.0,
            roll=9,
            wrist_turn=60.0,
            bow_down=17.0,
            lean=0.025,
            gain=0.83 + 0.24 * z[0],
            cap=0.103,
            gate=0.129,
            min_score=0.56,
            search=0.112,
            grip_x=0.005 * z[1],
            dx=0.033 * z[2],
            dy=0.018 * z[3],
            dz=0.008 + 0.019 * z[4],
            stand=0.035 * z[5],
            spacing=0.037 * z[6],
            opp=1.12 + 0.17 * z[7],
            pitch=5 * z[8],
            bend=5 * z[9],
            dwell=2.49,
            deposit=0.82 + 0.15 * z[10],
            vertical=0.81,
            place_x=0.031 + 0.042 * z[11],
            place_z=0.021 * z[12],
            delay=bool(j % 3 == 2),
            stagger=4,
            release_opp=0.36 + 0.35 * z[13],
            gap_z=0.014,
            clear_y=0.023,
            clear_z=0.03,
        )
        if j == 1:
            k.update(gain=0.0)
        yield coerce(k)


def jobs(path, n):
    examples = list(eligible())
    for j, k in enumerate(candidates(n)):
        for i, f in examples:
            yield path, i, j, f, k


def assess(dst, i, j, f, k):
    trial(dst, i, j, f, k)
    return evaluate(dst / f"{i:06d}" / f"{j:04d}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=34)
    p.add_argument("--count", type=int, default=14)
    p.add_argument("--dest", default="portable")
    a = p.parse_args()
    out = TRAIN / a.dest
    results = parallel(assess, jobs(out, a.count), a.workers)
    stats(results)
    save(out / "deposits.json", results)
