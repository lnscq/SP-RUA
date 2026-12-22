"""Check a small shortlist on the new development starts. Excludes all reserved validation resets."""

import argparse

from s2b.agent import save
from s2b.onboard.reflect import read

from .outcomes import aggregate
from .practice import parallel
from .refine import NEXT, run
from .resets import TRAIN, ids

ROOT = TRAIN / "development" / "hardware"


def jobs():
    training = read(NEXT / "summary.json")["choices"]
    for j in range(5):
        for row in read(TRAIN / "hardware2.json"):
            if row["i"] in ids("dev") and "features" in row:
                option = training[row["op"]][j]
                yield ROOT, row, option["candidate"], option["parameters"]


def select(data):
    train = read(NEXT / "summary.json")["choices"]
    choices = aggregate(data)
    ret = {}
    for op, ranked in choices.items():
        table = {v["candidate"]: v["quality"] for v in train[op]}
        for row in ranked:
            row["training"] = table[row["candidate"]]
            row["combined"] = 0.55 * row["training"] + 0.45 * row["quality"]
        best = max(ranked, key=lambda r: r["combined"])
        ret[op] = best
        print(
            op,
            best["candidate"],
            round(best["training"], 3),
            [round(x, 3) for x in best["values"]],
            flush=True,
        )
    return dict(choices=ret, candidates=choices, trials=data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=12)
    rows = parallel(run, list(jobs()), p.parse_args().workers)
    save(ROOT / "summary.json", select(rows))
