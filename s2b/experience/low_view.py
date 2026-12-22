"""Practice a shared requirement for agreement between upper-surface observations, then test new poses."""

import argparse

from s2b.agent import save
from s2b.onboard.reflect import read

from .crouch import report, rows, trial
from .low_contact import rank
from .practice import parallel
from .resets import TRAIN, ids


def configs():
    choice = rank(read(TRAIN / "crouch/summary.json"))[0]
    k = choice["params"]
    # Common lower-body posture. Reflect the signs when changing the grasping hand.
    for residual in ([0.0, 0.0, 0.0], [0.02, 0.012, 0.0], [0.026, 0.014, -0.016], [0.025, 0.0, 0.01]):
        for left in [False, True]:
            for full in [True, False]:
                yield dict(k, face=1.0 if full else 0.54, hand=1 if left else -1, residual=residual)


def check_options():
    ret = []
    for j, group in enumerate(["crouch", "low", "low_view"]):
        ranked = rank(read(TRAIN / group / "summary.json"))
        ret += [dict(row, candidate=1000 * j + row["candidate"]) for row in ranked[:4]]
    return sorted(ret, key=lambda r: -r["quality"])[:5]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=15)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        top = check_options()
        candidates = [(r["candidate"], r["params"]) for r in top]
        batch = [r for r in rows() if r["v"] or r["i"] in ids("dev")]
        out = TRAIN / "development" / "shared" / "low_view"
    else:
        candidates = list(enumerate(configs()))
        batch = [r for r in rows() if r["v"] == 0 and r["i"] in ids("train")]
        out = TRAIN / "low_view"
    cases = [(out, r["i"], r["v"], j, r["features"], k) for j, k in candidates for r in batch]
    data = parallel(trial, cases, a.workers)
    report(data)
    if a.check:
        dev = rank(data)
        for r in dev:
            train = next(q for q in top if q["candidate"] == r["candidate"])
            r["combined"] = 0.3 * train["quality"] + 0.7 * r["quality"]
        best = max(dev, key=lambda r: r["combined"])
        save(out / "summary.json", dict(chosen=best, options=dev, train=top, trials=data))
    else:
        save(out / "summary.json", data)
