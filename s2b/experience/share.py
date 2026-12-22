"""One profile per reusable actuator. Evaluate it unchanged on unseen positions and load groups."""

import argparse
from functools import lru_cache

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from . import convey, footwork, guided
from .practice import parallel
from .resets import TRAIN, ids, index

DEST = TRAIN / "development" / "shared"
SOURCES = dict(hand=["portable", "guided"], pair=["convey", "bearing"], step=["foot", "stride"])


@lru_cache(1)
def strata():
    # Used strictly offline to weight each instruction equally. The exported profile contains only floats.
    return {i: key for key, g in index().items() for i in g["train"] + g["dev"]}


def candidates(kind):
    pack = []
    for j, src in enumerate(SOURCES[kind]):
        records = read(TRAIN / src / ("deposits.json" if kind == "hand" else "summary.json"))
        for q in records:
            pack.append(dict(q, candidate=q["candidate"] + 1000 * j))
    return pack


def group_stats(sample):
    scores = {}
    for r in sample:
        scores.setdefault(strata()[r["episode"]], []).append(r["reward"])
    return {g: dict(n=len(rewards), value=float(np.mean(rewards))) for g, rewards in scores.items()}


def balanced(scores):
    x = np.array([v["value"] for v in scores.values()])
    return float(0.72 * np.mean(x) + 0.28 * np.mean(np.sort(x)[: max(1, len(x) // 3)]))


def ranking(records):
    table = []
    for j in sorted({q["candidate"] for q in records}):
        subset = [q for q in records if q["candidate"] == j]
        params = subset[0]["params"]
        assert all(r["params"] == params for r in subset)
        stats = group_stats(subset)
        table.append(
            dict(candidate=j, quality=balanced(stats), params=params, groups=stats, attempts=len(subset))
        )
    return sorted(table, key=lambda q: -q["quality"])


def shortlist(kind, n):
    training = ranking(candidates(kind))
    sets = []
    for option in training:
        if len(sets) >= n:
            break
        if option["params"] not in [k["params"] for k in sets]:
            sets.append(option)
    return sets


def jobs(kind, out, options):
    rows = read(TRAIN / ("footwork.json" if kind == "step" else "perception.json"))
    dev = ids("dev")
    for option in options:
        for r in rows:
            i = r["i"]
            v = r["v"]
            if v == 0 and i not in dev:
                continue
            if kind == "hand" and r["op"] in ("pinch", "covered"):
                f = dict(r["features"], reach_class="hand")
                yield kind, out, i, v, option["candidate"], f, option["params"]
            if kind == "pair" and r["op"] == "wide":
                yield kind, out, i, v, option["candidate"], r["features"], option["params"]
            if kind == "step" and r.get("f"):
                yield kind, out, i, v, option["candidate"], r, option["params"]


def exercise(kind, out, i, v, j, f, k):
    if kind == "hand":
        return guided.apply(out, i, v, j, f, k)
    if kind == "pair":
        return convey.assess(out, i, v, j, f, k)
    if kind == "step":
        return footwork.trial(out, f, j, k)
    raise ValueError(kind)


def select(options, records):
    variants = sorted({r["variation"] for r in records})
    for option in options:
        j = option["candidate"]
        s = [q for q in records if q["candidate"] == j]
        option["development"] = {str(v): group_stats([r for r in s if r["variation"] == v]) for v in variants}
        base = option["quality"]
        macro = [balanced(d) for d in option["development"].values()]
        option["scores"] = dict(train=base, development=macro)
        option["combined"] = float(0.30 * base + 0.48 * np.mean(macro) + 0.22 * min(macro))
        print(j, len(s), np.round([base, *macro, option["combined"]], 3), flush=True)
    win = max(options, key=lambda q: q["combined"])
    # A descriptive stability check: how often does excluding an instruction change the recommendation?
    excluded = {}
    for key in sorted(set().union(*(q["groups"] for q in options))):

        def reduced(d):
            return balanced({t: v for t, v in d.items() if t != key})

        def score(q):
            dev = [reduced(d) for d in q["development"].values()]
            return 0.30 * reduced(q["groups"]) + 0.48 * np.mean(dev) + 0.22 * min(dev)

        excluded[key] = max(options, key=score)["candidate"]
    return dict(chosen=win, options=options, leave_one_out=excluded, trials=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=SOURCES)
    p.add_argument("--workers", type=int, default=22)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--dest", default="")
    a = p.parse_args()
    out = DEST / (a.dest or a.kind)
    options = shortlist(a.kind, a.count)
    todo = list(jobs(a.kind, out, options))
    print(a.kind, [(r["candidate"], round(r["quality"], 3)) for r in options], len(todo), flush=True)
    results = parallel(exercise, todo, a.workers)
    report = select(options, results)
    save(out / "summary.json", report)
    print("best common profile", report["chosen"]["candidate"])
