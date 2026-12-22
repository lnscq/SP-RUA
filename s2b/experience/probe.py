"""Training and development playback, using the agent's cached first looks."""

import argparse

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.rua import client

from .ground import V1
from .practice import execute, parallel
from .resets import TRAIN, ids


def initial(i):
    return TRAIN / "scan" / f"{i:06d}"


def contacts(cmd):
    """Include both gripper transitions, carry, placement and a stable post-release view."""
    n = len(cmd.ref)
    times = set(np.rint(np.linspace(0, n - 1, 12)).astype(int).tolist())
    if "imitate" in cmd.phases or not cmd.phases:
        for q in cmd.fingers.reshape(n, 2, 6)[:, :, 2:].mean(axis=2).T:
            active = q > 0.46
            edges = np.flatnonzero(active[1:] != active[:-1]) + 1
            for j in edges[:6]:
                times.update([int(j) - 20, int(j), int(j) + 30])
    else:
        times.update(round(v[-1] * 50) for v in cmd.phases.values())
    return sorted(k for k in times if k >= 0 and k < n)


def baseline(i):
    dst = TRAIN / "baseline" / f"{i:06d}"
    if (dst / "experience.json").exists():
        return read(dst / "experience.json")
    decision = read(initial(i) / "plan/decision.json")
    cmd, anchors = client.compile_program(decision, V1 / "bank")
    changes = []

    def policy(cmd, k, odom, q, photo, lens):
        if k in anchors:
            delta = client.visual_delta(anchors.pop(k), photo, odom, lens)
            client.adjust(cmd, k, delta)
            changes.append(dict(k=int(k), delta=delta.tolist()))

    n = len(cmd.ref) + 50
    execute(i, cmd, dst, looks=set([*contacts(cmd), *anchors, n - 1]), policy=policy, ticks=n)
    row = dict(episode=i, program=decision["program"], ticks=n)
    save(dst / "gaze.json", changes)
    save(dst / "experience.json", row)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--part", choices=["train", "dev", "all"], default="all")
    opt = p.parse_args()
    samples = ids("train") + ids("dev") if opt.part == "all" else ids(opt.part)
    parallel(baseline, [(i,) for i in samples], opt.workers)
