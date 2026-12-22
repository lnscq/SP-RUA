"""Shortlist the transferable single-hand variants on separate development starts."""

import argparse

from s2b.agent import save
from s2b.onboard.reflect import read

from .deposit import evaluate, stats
from .picking import eligible, trial
from .practice import parallel
from .resets import TRAIN
from .transfers import rankings

SOURCES = ["hold", "transport", "landing", "uncage", "delayed"]
TYPES = ["near", "turn", "raise", "lower"]
DEST = TRAIN / "development" / "grasp"


def shortlist(sources=SOURCES):
    table = []
    for slot, group in enumerate(sources):
        for row in read(TRAIN / group / "deposits.json"):
            table.append(dict(row, candidate=1000 * slot + row["candidate"]))
    return rankings(table)


def jobs(out, training, types, m):
    for name in types:
        for option in training[name][:m]:
            for i, f in eligible("dev", groups=[name]):
                if name in ("raise", "lower") and f["height"] > 0.155:
                    continue
                yield out, i, option["candidate"], f, option["params"]


def try_candidate(out, i, j, f, k):
    trial(out, i, j, f, k)
    return evaluate(out / f"{i:06d}" / f"{j:04d}")


def choose(training, trials):
    ret = {}
    for name, options in rankings(trials).items():
        train = {v["candidate"]: v["quality"] for v in training[name]}
        for row in options:
            row["training"] = train[row["candidate"]]
            row["combined"] = 0.49 * row["training"] + 0.51 * row["quality"]
        ret[name] = max(options, key=lambda r: r["combined"])
    return ret


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--m", type=int, default=6)
    a = p.parse_args()
    train = shortlist()
    records = parallel(try_candidate, jobs(DEST, train, TYPES, a.m), a.workers)
    stats(records)
    choices = choose(train, records)
    save(DEST / "summary.json", dict(sources=SOURCES, choices=choices, trials=records))
    for name, r in choices.items():
        print(name, r["candidate"], r["combined"])
