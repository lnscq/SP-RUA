"""Test whether a pooled pre-contact residual and a slower test lift persist after relocation."""

import argparse

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from .crouch import report, rows, trial
from .practice import parallel
from .resets import TRAIN, ids


def options():
    data = read(TRAIN / "crouch/summary.json")
    quality = {
        j: float(np.mean([r["reward"] for r in data if r["candidate"] == j]))
        for j in {r["candidate"] for r in data}
    }
    s = [r for r in data if r["candidate"] == max(quality, key=quality.get)]
    raw = s[0]["params"]
    base = {
        key: float(round(v / (5.0 if abs(v) > 4 else 0.005)) * (5.0 if abs(v) > 4 else 0.005))
        for key, v in raw.items()
    }
    # Central tendency over all training starts. Use the outward side of the hand as lateral positive.
    errors = np.array([r["status"]["grasp"]["offset"] for r in s])
    residual = np.rint(np.median(errors, 0) * np.array([-1.0, 1.0, -0.75]) / 0.005) * 0.005
    finger_bias = (
        np.rint(np.mean([r["status"]["grasp"]["offset"] for r in s if r["held"] > 0.8], 0)[1] / 0.005) * 0.005
        if any(r["held"] > 0.8 for r in s)
        else 0.0
    )
    for scale in (0.0, 0.65, 1.2):
        for lateral in (0.0, -finger_bias):
            x, y, z = residual * scale
            for slow in (False, True):
                candidate = dict(base, residual=np.round([x, y + lateral, z], 4).tolist())
                if slow:
                    candidate.update(rise_time=1.47, low_test=0.90, rise_duration=2.94, angle_ratio=0.94)
                yield candidate


def rank(data):
    result = []
    for j in sorted({r["candidate"] for r in data}):
        s = [r for r in data if r["candidate"] == j]
        values = [r["reward"] for r in s]
        result.append(
            dict(
                candidate=j,
                quality=float(0.77 * np.mean(values) + 0.23 * np.percentile(values, 20)),
                params=s[0]["params"],
            )
        )
    return sorted(result, key=lambda r: -r["quality"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        top = rank(read(TRAIN / "low/summary.json"))[:4]
        candidates = [(r["candidate"], r["params"]) for r in top]
        batch = [r for r in rows() if r["v"] or r["i"] in ids("dev")]
        out = TRAIN / "development" / "shared" / "low"
    else:
        candidates = list(enumerate(options()))
        batch = [r for r in rows() if r["v"] == 0 and r["i"] in ids("train")]
        out = TRAIN / "low"
    jobs = [(out, r["i"], r["v"], j, r["features"], k) for j, k in candidates for r in batch]
    result = parallel(trial, jobs, a.workers)
    report(result)
    if a.check:
        dev = rank(result)
        for r in dev:
            train = next(q for q in top if q["candidate"] == r["candidate"])
            r["combined"] = 0.3 * train["quality"] + 0.7 * r["quality"]
        best = max(dev, key=lambda r: r["combined"])
        save(out / "summary.json", dict(chosen=best, options=dev, train=top, trials=result))
    else:
        save(out / "summary.json", result)
