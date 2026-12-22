"""Refine the free-space part of a grasp using the carried pose and the visible landing area."""

import argparse

import numpy as np
from scipy.stats import qmc

from s2b.agent import save
from s2b.onboard.reflect import read

from .picking import eligible, trial
from .practice import parallel
from .resets import TRAIN
from .transfers import rankings


def arc_probes(params, n):
    for j, r in enumerate(qmc.LatinHypercube(d=11, seed=5151).random(n)):
        z = r * 2 - 1 if j else np.zeros_like(r)
        if j % 6 == 5:
            yield dict(
                params,
                step_delta=0.24 + z[1] * 0.112,
                place_z=0.088 + z[2] * 0.055,
                place_x=0.070 + z[3] * 0.04,
            )
        else:
            yield dict(
                params,
                arc=48 + 15 * z[0],
                wrist_turn=62 + 21 * z[1],
                bow=0.013 * z[2],
                tip=5 + 10 * z[3],
                place_z=0.074 + z[4] * 0.073,
                place_x=0.073 + z[5] * 0.103,
                place_y=-0.047 + z[6] * 0.086,
                lean=0.026 + 0.028 * z[7],
                bow_down=15 + 11 * z[8],
                roll=9 + 8 * z[9],
                deposit=0 if j % 3 == 1 else 1.0 + 0.55 * z[10],
                vertical=0.12,
                xy=1.20,
                descent=0.91,
            )


def release_probes(params, n):
    for j, r in enumerate(qmc.LatinHypercube(d=13, seed=921).random(n)):
        z = r * 2 - 1 if j > 1 else np.zeros_like(r)
        stagger = 0 if j % 4 == 0 else int(6 + 5 * z[8])
        yield dict(
            params,
            release_opp=0.52 + 0.52 * z[0] if j else 0.0,
            clear_x=0.022 + 0.055 * z[1],
            clear_z=0.029 + 0.041 * z[2],
            clear_y=0.028 + 0.032 * z[3],
            clear_tip=-4 + 14 * z[4],
            untuck=0.94 + 0.25 * z[5],
            deposit=0.84 + 0.33 * z[6],
            gap_z=0.009 + 0.028 * z[7],
            stagger=stagger,
            vertical=0.72 + 0.53 * z[9],
            roll_trim=0.17 * z[10],
            tip_trim=0.2 * z[11],
            place_x=0.027 + 0.027 * z[12],
        )


def delayed(params, n):
    for j, probe in enumerate(release_probes(params, n)):
        adjustment = 0 if j % 3 == 1 else 10 if j % 3 == 2 else 4
        yield dict(probe, delay=True, settling=adjustment)


def tasks(dst, typ, n, delay=False):
    top = rankings(read(TRAIN / "transport/summary.json"))[typ][0]["params"]
    if delay:
        options = delayed(top, n)
    elif typ == "turn":
        options = arc_probes(top, n)
    elif typ in ("raise", "lower"):
        options = release_probes(top, n)
    else:
        raise ValueError(typ)
    for j, k in enumerate(options):
        config = {name: round(float(v), 6) if not isinstance(v, int) else v for name, v in k.items()}
        for i, f in eligible(groups=[typ]):
            yield dst, i, j, f, config


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--dest", default="landing")
    p.add_argument("--count", type=int, default=28)
    p.add_argument("--type", default="turn")
    p.add_argument("--delay", action="store_true")
    a = p.parse_args()
    dst = TRAIN / a.dest
    out = parallel(trial, tasks(dst, a.type, a.count, a.delay), a.workers)
    save(dst / "summary.json", out)
    print(rankings(out)[a.type][:4])
