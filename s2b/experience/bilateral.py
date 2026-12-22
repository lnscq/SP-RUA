"""Practice bilateral acquisition using encoders and onboard image evidence only."""

import argparse

import numpy as np
from scipy.stats import qmc

from s2b.agent import save
from s2b.onboard.reflect import read

from .coupling import at
from .enclose import Enclose, contact, grip_family, hands, path
from .practice import execute, parallel
from .resets import TRAIN, ids


def rating(cmd, f, k, signal):
    hook = k["style"] != "clamp"
    c, w = contact(f, k["style"])
    p = hands(signal["poses"], hook)
    r = hands(signal["reference"], hook)
    delta = (signal["requests"] - signal["fingers"]).reshape(-1, 2, 6)
    sep = np.linalg.norm(np.diff(p, axis=1)[:, 0], axis=1)
    sep0 = np.linalg.norm(np.diff(r, axis=1)[:, 0], axis=1)
    scores = {}
    for name in ("grasp", "load", "lift", "steady"):
        j = at(cmd, name)
        q = np.median(delta[j - 14 : j + 1], axis=0)
        stress = np.std(q[:, 2:], 1) + 0.16 * np.mean(np.abs(q[:, 2:]), axis=1) + 0.29 * np.abs(q[:, 0])
        scores[name] = dict(
            center=p[j].mean(0).tolist(),
            gap=float(sep[j]),
            requested=float(sep0[j]),
            strain=stress.tolist(),
            heights=p[j, :, 2].tolist(),
            level=float(abs(p[j, 0, 2] - p[j, 1, 2])),
        )
    s = scores["steady"]
    contact_signal = np.min(
        np.clip((np.array([scores[n]["strain"] for n in ("load", "steady")]) - 0.001) / 0.019, 0, 1), 0
    )
    stall = 0.64 * contact_signal.min() + 0.36 * contact_signal.mean()
    if not hook:
        stall = np.clip((s["gap"] - s["requested"] - 0.015) / 0.052, 0.0, 1.0)
    balance = np.clip((signal["poses"][-1, 0, 2] - 0.48) / 0.19, 0.0, 1.0)
    grip = np.exp(-abs(s["gap"] - w) / 0.044)
    lift = np.clip((s["center"][2] - scores["grasp"]["center"][2]) / 0.126, 0.0, 1.0)
    score = (0.57 * stall + 0.29 * grip + 0.14 * np.exp(-s["level"] / 0.045)) * balance * lift
    return dict(quality=float(score), stall=float(stall), balance=float(balance), stages=scores)


def trial(dst, i, j, f, k, perturb=None):
    out = dst / f"{i:06d}" / f"{j:04d}"
    if (out / "experience.json").exists():
        rec = read(out / "experience.json")
        assert rec["features"] == f and rec["params"] == k
        return rec
    cmd = path(f, k)
    policy = Enclose(cmd, f, k)
    looks = {
        at(cmd, name)
        for name in (
            "approach",
            "inspect",
            "surround",
            "grasp",
            "load",
            "lift",
            "steady",
            "transport",
            "position",
            "release",
            "withdraw",
            "observe",
        )
        if name in cmd.phases
    }
    n = len(cmd.ref) + 10
    signal = execute(i, cmd, out, looks=looks, policy=policy, ticks=n, perturb=perturb)
    record = dict(
        episode=i,
        candidate=j,
        group=grip_family(f),
        params=k,
        features=f,
        changes=policy.changes,
        duration=n / 50.0,
        **rating(cmd, f, k, signal),
    )
    save(out / "experience.json", record)
    return record


def coerce(k):
    return {key: round(float(v), 6) if not isinstance(v, (int, str, bool)) else v for key, v in k.items()}


def probes(kind, n):
    for j, x in enumerate(qmc.LatinHypercube(d=13, seed=4181).random(n)):
        z = x * 2 - 1 if j >= 2 else np.zeros_like(x)
        hook = j % 2 == 1
        if kind == "cart":
            hook = False
        style = ("ear" if kind == "handles" else "hook") if hook else "clamp"
        yield coerce(
            dict(
                style=style,
                gap=(0.023 if hook else 0.033) * z[0],
                stand=0.072 * z[1],
                dx=0.049 * z[2],
                dz=0.036 * z[3],
                roll=16 * z[4],
                pitch=18 * z[5],
                twist=13 * z[6],
                drop=0.041 * z[7],
                bend=10 * z[8],
                pull=-0.029 + 0.055 * z[9],
                squeeze=0.018 * z[10],
                hold=j % 4 // 2,
                gain=0.0 if j % 5 == 4 else 0.78 + 0.28 * z[11],
                keep=0.31 + 0.4 * z[12],
                visual=0.76 if j >= 2 else 0,
            )
        )


def eligible(part="train", source="wide"):
    samples = {}
    for row in read(TRAIN / (source + ".json")):
        if row["i"] not in ids(part) or "features" not in row:
            continue
        f = row["features"]
        kind = grip_family(f)
        samples.setdefault(kind, []).append((row["i"], f))
    return samples


def jobs(dst, n, m, groups):
    samples = eligible()
    groups = groups or list(samples)
    options = {g: list(probes(g, n)) for g in groups}
    for j in range(n):
        for g in groups:
            for i, f in samples[g][:m]:
                yield dst, i, j, f, options[g][j]


def report(rows):
    for g in sorted({r["group"] for r in rows}):
        group = [r for r in rows if r["group"] == g]
        values = []
        for j in sorted({r["candidate"] for r in group}):
            subset = [r for r in group if r["candidate"] == j]
            values.append(
                (
                    round(np.mean([r["quality"] for r in subset]), 3),
                    j,
                    subset[0]["params"]["style"],
                    [round(r["stall"], 2) for r in subset],
                )
            )
        print(g, sorted(values, reverse=True)[:6], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--dest", default="enclose")
    p.add_argument("--groups", nargs="+")
    p.add_argument("--n", type=int, default=14)
    p.add_argument("--m", type=int, default=3)
    opt = p.parse_args()
    d = TRAIN / opt.dest
    rows = parallel(trial, jobs(d, opt.n, opt.m, opt.groups), opt.workers)
    save(d / "summary.json", rows)
    report(rows)
