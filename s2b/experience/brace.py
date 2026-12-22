"""Compute a common posture law from high and low contacts, then challenge it with changed layouts."""

import argparse

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from .convey import assess
from .paired_skill import adapt
from .paired_view import cache
from .practice import parallel
from .resets import TRAIN, ids
from .share import DEST, ranking, select
from .shifts import training_starts


def learn_endpoints():
    dev = read(DEST / "pair" / "surface.json")
    a = dev["chosen"]["params"]
    rows = read(TRAIN / "convey/surface.json") + [
        dict(r, candidate=r["candidate"] + 1000) for r in read(TRAIN / "bearing/surface.json")
    ]
    # Posture-conditioned pooling over all low workspaces. Keep the same transport controls.
    contacts = [r for r in rows if r["features"]["center"][2] < 0.32]
    ranked = ranking(contacts)
    p = ranked[0]["params"]
    terms = "gap stand dx dz roll pitch twist drop bend pull squeeze gain keep".split()
    low = {t: p[t] for t in terms}
    return a, low


def options():
    a, b = learn_endpoints()
    yield dict(a)
    # Pooling on height, not dividing the data by particular receivers.
    for cutoff in (0.49, 0.57):
        for factor in (0.0, 0.6, 1.0):
            yield dict(upright=a, lower=b, transition=cutoff, grip_middle=factor)
    strong = dict(b, stand=b["stand"] - 0.035, drop=b["drop"] + 0.027)
    for adjust in (dict(curl_move=0.63, step=0.093, period=0.65), dict(), dict(squeeze=-0.034, roll=5.0)):
        yield dict(upright=dict(a, **adjust), lower=strong, transition=0.53, grip_middle=0.6)


def value(r):
    stages = r["stages"]
    f = r["features"]
    # A gap that collapses well below the rim width after lifting contradicts a visual match.
    support = float(np.clip((stages["steady"]["gap"] - f["width"] + 0.07) / 0.055, 0.0, 1.0))
    motion = [v["agreement"] if v else 0.0 for key, v in r["surface"].items() if key != "grasp"]
    vision = float(np.clip((min(motion) - 0.29) / 0.36, 0.0, 1.0))
    return (0.48 * r["reward"] + 0.30 * vision + 0.22 * r["proprio"]) * (0.46 + 0.54 * support)


def trial(out, r, j, option):
    i, v = r["i"], r["v"]
    f, k = adapt(r["features"], option)
    data = assess(out, i, v, j, f, k)
    rec = cache(out, data)
    return dict(rec, params=option, actual=k, visual_reward=rec["reward"], reward=value(rec))


def samples(check=False):
    cases = set(training_starts())
    for r in read(TRAIN / "perception.json"):
        if r["op"] != "wide":
            continue
        i, v = r["i"], r["v"]
        if check:
            if v or i in ids("dev"):
                yield r
        elif i in cases and not v:
            yield r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=23)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    out = DEST / "brace" if a.check else TRAIN / "brace"
    if a.check:
        top = ranking(read(TRAIN / "brace/summary.json"))
        chosen = top[:3]
        if all(q["candidate"] != 0 for q in chosen):
            chosen.append(next(q for q in top if q["candidate"] == 0))
        proposals = [(q["candidate"], q["params"]) for q in chosen]
    else:
        proposals = list(enumerate(options()))
    todo = [(out, r, j, k) for j, k in proposals for r in samples(a.check)]
    print(len(todo), flush=True)
    data = parallel(trial, todo, a.workers)
    for v in ranking(data):
        print(v["candidate"], round(v["quality"], 4), flush=True)
    save(out / "summary.json", select(chosen, data) if a.check else data)
