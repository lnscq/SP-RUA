"""Learn a contact offset grid across compact cylindrical workpieces in training only."""

import argparse
from itertools import product

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.onboard.skills import compile_skill

from .calibrate import eligible
from .coupling import at, grasp_evidence, response, timing
from .practice import execute, parallel
from .probe import initial
from .resets import TRAIN


def examples():
    for i in eligible():
        f = read(initial(i) / "plan/decision.json")["features"][0]
        c = np.asarray(f["center"])
        if (
            np.linalg.norm((c - np.asarray(f["goal"]))[:2]) > 0.18
            and 0.038 < f["width"] < 0.08
            and f["height"] / f["width"] > 1.65
        ):
            yield i


def grid():
    return [
        dict(dx=x, dy=y, opposition=yaw)
        for x, y, yaw in product([-0.048, -0.034, -0.020, -0.006], [-0.005, 0.01, 0.025], [1.16, 0.72])
    ]


def offset_command(features, weights, dx, dy, opposition):
    cmd = timing(compile_skill(features, weights)[0], opposition=opposition)
    a = features[0]["angle"]
    h = np.argmax(cmd.fingers[at(cmd, "grasp")].reshape(2, 6)[:, 2:].mean(1))
    fwd = np.array([np.cos(a), np.sin(a), 0])
    lat = np.array([-np.sin(a), np.cos(a), 0]) * (1 if h == 0 else -1)
    offset = dx * fwd + dy * lat
    t = np.arange(len(cmd.ref))
    profile = np.interp(
        t,
        [at(cmd, p) for p in ["approach", "preshape", "outside", "surround", "grasp", "lift", "transport"]],
        [0, 0.6, 1, 1, 1, 1, 0],
    )
    cmd.ref[:, 2 + h, :3] += profile[:, None] * offset
    return cmd


def test(i, j, params):
    dst = TRAIN / "reach" / f"{i:06d}" / f"{j:03d}"
    if (dst / "experience.json").is_file():
        return read(dst / "experience.json")
    plan = read(initial(i) / "plan/decision.json")
    cmd = offset_command(plan["features"], plan["weights"], **params)
    looks = [
        at(cmd, name) for name in ("outside", "surround", "grasp", "lift", "position", "release", "observe")
    ]
    signal = execute(i, cmd, dst, looks=looks)
    signals = response(cmd, signal)
    row = dict(episode=i, candidate=j, held=grasp_evidence(signals), params=params, signals=signals)
    save(dst / "experience.json", row)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=22)
    opt = p.parse_args()
    rows = parallel(
        test, [(i, j, params) for j, params in enumerate(grid()) for i in examples()], opt.workers
    )
    save(TRAIN / "reach/summary.json", rows)
    print(len(rows), sum(r["held"] >= 0.8 for r in rows))
