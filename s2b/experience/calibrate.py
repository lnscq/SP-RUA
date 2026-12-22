"""Pair actuator timing ablations on training views that the original agent routed to carry."""

import argparse

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.onboard.skills import compile_skill

from .coupling import at, grasp_evidence, response, timing
from .practice import execute, parallel
from .probe import initial
from .resets import TRAIN, ids

TIMING = [
    dict(early=0),
    dict(),
    dict(opposition=1.03),
    dict(opposition=1.33),
    dict(opposition=1.15, grasp_time=2.92),
]


def trial(i, j):
    dst = TRAIN / "coupling" / f"{i:06d}" / str(j)
    if (dst / "experience.json").is_file():
        return read(dst / "experience.json")["held"]
    plan = read(initial(i) / "plan/decision.json")
    cmd = compile_skill(plan["features"], plan["weights"])[0]
    cmd = timing(cmd, **TIMING[j])
    looks = [
        at(cmd, name)
        for name in ("outside", "surround", "grasp", "lift", "transport", "position", "release", "observe")
    ]
    signal = execute(i, cmd, dst, looks=looks)
    signals = response(cmd, signal)
    value = grasp_evidence(signals)
    save(dst / "experience.json", dict(episode=i, params=TIMING[j], signals=signals, held=value))
    return i, j, round(value, 4)


def eligible():
    for i in ids("train"):
        plan = read(initial(i) / "plan/decision.json")
        if plan["program"] == "carry":
            yield i


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    samples = list(eligible())
    parallel(trial, [(i, j) for j in range(len(TIMING)) for i in samples], a.workers)
