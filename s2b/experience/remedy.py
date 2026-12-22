"""Evaluate bounded recovery on training and development, retaining both attempts in a single trace."""

import argparse

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from .carry import make
from .coupling import at, grasp_evidence, response
from .practice import execute, parallel
from .recover import OPEN, Recovery
from .resets import TRAIN
from .share import DEST
from .shifts import offset


def variants():
    for shift in [
        (0.3, 0.32, 0.0),
        (-0.45, 0.25, -0.55),
        (0.2, 0.12, 0.6),
        (0.0, -0.2, -0.7),
        (0.0, 0.0, 0.0),
    ]:
        yield dict(zip(["forward", "inward", "height"], shift))


def sources():
    data = read(DEST / "hand/summary.json")
    option = data["chosen"]
    ref = [
        dict(q, variation=0) for q in read(TRAIN / "guided/deposits.json") if q["params"] == option["params"]
    ]
    changed = [q for q in data["trials"] if q["candidate"] == option["candidate"]]
    return ref + changed


def exercise(out, r, j, k):
    i, v = r["episode"], r["variation"]
    d = out / f"shift{v}" / f"{i:06d}" / f"{j:04d}"
    if (d / "experience.json").is_file():
        prior = read(d / "experience.json")
        assert prior["recovery"] == k and prior["params"] == r["params"]
        return prior
    f = dict(r["features"], reach_class="hand")
    cmd = make(f, r["params"])
    policy = Recovery(cmd, f, r["params"], k)
    limit = len(cmd.ref) + OPEN + at(cmd, "lift") - at(cmd, "inspect") + 25
    data = execute(
        i, cmd, d, ticks=limit, looks=policy.looks, policy=policy, perturb=offset(i, v) if v else None
    )
    result = 0.0
    if not policy.stopped:
        result = grasp_evidence(response(cmd, data))
    recovered = bool(policy.retry and not policy.stopped and result > 0.8)
    sub = dict(
        episode=i,
        variation=v,
        group=r["group"],
        candidate=j,
        features=f,
        params=r["params"],
        recovery=k,
        held=result,
        original=r["held"],
        changes=policy.changes,
        retried=policy.retry,
        stopped=policy.stopped,
        recovered=recovered,
        duration=(len(cmd.ref) - 1) / 50.0,
    )
    save(d / "executed_clock.json", cmd.phases)
    save(d / "experience.json", sub)
    return sub


def summary(data):
    options = []
    for j in sorted({q["candidate"] for q in data}):
        group = [q for q in data if q["candidate"] == j]
        counts = {}
        for r in group:
            if not r["retried"]:
                continue
            counts.setdefault(r["group"], []).append(float(r["recovered"]))
        value = float(np.mean([np.mean(v) for v in counts.values()])) if counts else 0.0
        options.append(
            dict(
                candidate=j,
                params=group[0]["recovery"],
                quality=value,
                groups=counts,
                attempted=sum(q["retried"] for q in group),
                stopped=sum(q["stopped"] for q in group),
                recovered=sum(q["recovered"] for q in group),
            )
        )
        print(
            j,
            options[-1]["attempted"],
            options[-1]["stopped"],
            options[-1]["recovered"],
            round(value, 3),
            flush=True,
        )
    return dict(chosen=max(options, key=lambda v: v["quality"]), options=options, trials=data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=15)
    a = p.parse_args()
    out = TRAIN / "retry"
    # Prior signal chooses difficult practice examples, never whether to try again at inference time.
    eligible = [r for r in sources() if r["signals"]["lift"]["asymmetry"] < 0.001]
    print(len(eligible), flush=True)
    todo = [(out, r, j, k) for j, k in enumerate(variants()) for r in eligible]
    data = parallel(exercise, todo, a.workers)
    save(out / "summary.json", summary(data))
