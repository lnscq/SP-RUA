"""Practice grasp acquisition and placement with actuator lag and visual-servo ablations."""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from s2b.agent import save
from s2b.onboard.reflect import read

from .carry import Alignment, family, make
from .coupling import active_hand, at, grasp_evidence, response
from .practice import execute, parallel
from .resets import TRAIN, ids


def trial(base, i, j, f, k, perturb=None):
    dst = base / f"{i:06d}" / f"{j:04d}"
    if (dst / "experience.json").exists():
        rec = read(dst / "experience.json")
        assert rec["features"] == f and rec["params"] == k
        return rec
    cmd = make(f, k)
    if k.get("guided"):
        from .sensitivity import Guided

        policy = Guided(cmd, f, k)
    else:
        policy = Alignment(cmd, f, k)
    looks = {
        at(cmd, name)
        for name in (
            "approach",
            "inspect",
            "surround",
            "grasp",
            "lift",
            "extract",
            "transport",
            "position",
            "release",
            "observe",
        )
        if name in cmd.phases
    }
    n = len(cmd.ref) + 45
    signal = execute(
        i, cmd, dst, looks=looks | policy.looks | {n - 1}, policy=policy, ticks=n, perturb=perturb
    )
    signals = response(cmd, signal)
    held = grasp_evidence(signals)
    h = active_hand(cmd)
    wrist = signal["poses"][:, 2 + h]
    rot = Rotation.from_quat(wrist[:, 3:], scalar_first=True)
    carried = wrist[:, :3] + rot.apply([0.140, 0.052 * (-1 if h == 0 else 1), 0.013])
    final = carried[at(cmd, "position")]
    lift = carried[at(cmd, "lift"), 2] - carried[at(cmd, "grasp"), 2]
    dist = float(np.linalg.norm(final[:2] - np.asarray(f["goal"])[:2]))
    quality = held * (0.55 + 0.45 * np.exp(-max(0.0, dist - 0.035) / 0.105)) * np.clip(lift / 0.042, 0, 1)
    rec = dict(
        episode=i,
        candidate=j,
        group=family(f),
        held=held,
        quality=float(quality),
        lift_m=float(lift),
        distance_m=dist,
        release=final.tolist(),
        params=k,
        features=f,
        changes=policy.changes,
        signals=signals,
        duration=n / 50.0,
    )
    save(dst / "experience.json", rec)
    return rec


def eligible(part="train", groups=None):
    indices = ids(part)
    for row in read(TRAIN / "pickup.json"):
        i = row["i"]
        if i not in indices or "features" not in row:
            continue
        f = row["features"]
        role = family(f)
        if role in ("near", "turn", "tall", "raise", "lower") and (not groups or role in groups):
            yield i, f


def variants():
    return [
        {},
        {"gain": 0.8},
        {"gain": 1.0, "opp": 0.76},
        {"gain": 0.88, "dx": -0.025, "dy": -0.005, "stand": -0.024},
        {"gain": 0.5, "dx": -0.024, "dy": 0.008, "dz": 0.01, "opp": 1.03},
        {"gain": 1.0, "hand": 1, "stand": 0.022},
    ]


def summary(rows):
    for name in sorted({r["group"] for r in rows}):
        trials = [r for r in rows if r["group"] == name]
        for j in sorted({r["candidate"] for r in trials}):
            chosen = [r for r in trials if r["candidate"] == j]
            print(
                name,
                j,
                len(chosen),
                sum(r["held"] > 0.8 for r in chosen),
                round(np.mean([r["quality"] for r in chosen]), 3),
                round(np.median([r["distance_m"] for r in chosen]), 3),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    jobs = [(TRAIN / "hold", i, j, f, k) for j, k in enumerate(variants()) for i, f in eligible()]
    for _, i, j, f, k in jobs:
        make(f, k).check(12)
    results = parallel(trial, jobs, a.workers)
    save(TRAIN / "hold/summary.json", results)
    summary(results)
