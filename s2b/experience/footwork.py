"""Practice shared lead-leg and clearance choices for low barriers and elevated floor contacts."""

import argparse

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.onboard.vision import View

from .bilateral import coerce
from .coupling import at
from .feet import command, foot_request, locate
from .fixtures import read_plan
from .hardware import frame
from .practice import execute, parallel
from .resets import TRAIN, ids
from .shifts import folder, offset, training_starts


def collect(i, v):
    root = folder(i, v)
    text, sem, moves = read_plan(root)
    op = foot_request(text, sem, moves)
    if op is None:
        return None
    try:
        return dict(i=i, v=v, op=op, f=locate(View(root / "input"), op, sem, moves))
    except (ValueError, np.linalg.LinAlgError, IndexError) as exc:
        return dict(i=i, v=v, op=op, error=str(exc))


def variants(n):
    for j, x in enumerate(qmc.LatinHypercube(d=11, seed=108290).random(n)):
        z = x * 2 - 1 if j > 1 else np.zeros_like(x)
        yield coerce(
            dict(
                lead=1 if j % 2 == 0 else -1,
                step=0.125 + 0.022 * z[0],
                period=1.39 + 0.213 * z[1],
                tau=0.247 + 0.034 * z[2],
                support=0.942 + 0.056 * z[3],
                shape=0.323 + 0.092 * z[4],
                margin=0.028 + 0.038 * z[5],
                clearance=0.086 + 0.051 * z[6],
                advance=0.045 + 0.036 * z[7],
                push=8 + 11 * z[8],
                contact=0.008 + 0.025 * z[9],
            )
        )


def adjusted(n):
    """Test the same approach bias in two operations. Shorten follow-through once both feet have landed."""
    for j, x in enumerate(qmc.LatinHypercube(d=11, seed=919573).random(n)):
        z = x * 2 - 1 if j >= 4 else np.zeros_like(x)
        lead = 1 if j % 2 == 0 else -1
        yield coerce(
            dict(
                lead=lead,
                step=0.131 + 0.017 * z[0],
                period=1.33 + 0.14 * z[1],
                tau=0.254 + 0.024 * z[2],
                support=0.935 + 0.052 * z[3],
                shape=0.265 + 0.072 * z[4],
                margin=0.035 + 0.021 * z[5],
                clearance=0.095 + 0.037 * z[6],
                advance=0.041 + 0.015 * z[7],
                push=5 + 6 * z[8],
                contact=0.006 + 0.012 * z[9],
                compensate=(0.046 if j < 2 else 0.073 if j < 4 else 0.065 + 0.033 * z[10]),
                exit=0.34,
            )
        )


def feedback(f, op, poses, cmd, dst):
    c = np.array(f["center"])
    u, v = frame(f["angle"])
    z = poses[:, 0, 2]
    balance = float(np.clip((np.percentile(z, 2) - 0.47) / 0.165, 0, 1))
    if op == "cross":
        # Check that both the toes and heels passed above the visible top.
        clearance = []
        margins = []
        for j in [4, 5]:
            foot = poses[:, j, :3]
            r = Rotation.from_quat(poses[:, j, 3:], scalar_first=True)
            heights = []
            for part in [-0.047, 0.028, 0.128]:
                point = foot + r.apply([part, 0.0, -0.034])
                d = (point - c) @ u
                over = np.abs(d) < f["depth"] * 0.5
                height = float(np.min(point[over, 2]) - f["height"]) if np.any(over) else -0.3
                heights.append(height)
            clearance.append(float(min(heights)))
            margins.append(float((foot[-1] - c) @ u))
        cleared = np.mean(np.clip((np.array(clearance) + 0.043) / 0.085, 0.0, 1.0))
        passed = np.clip((min(margins) - 0.05) / 0.41, 0, 1)
        return float(balance * (0.68 * cleared + 0.32 * passed)), dict(
            clearance=clearance, passed=margins, balance=balance
        )
    # A dark inner panel moving into the top of the camera view is visible when a lid rises.
    evidence = []
    for item in read(dst / "views.json"):
        rgb = cv2.imread(str(dst / item["image"]), cv2.IMREAD_GRAYSCALE)
        region = rgb[20:295, 156:-156]
        dark = cv2.morphologyEx((region < 52).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, _, stats, centers = cv2.connectedComponentsWithStats(dark, 8)
        sizes = [size for (x, y, w, h, size) in stats[1:] if w > 45 and h > 15 and w < 260]
        evidence.append(float(max(sizes, default=0)))
    reach = np.min(np.linalg.norm(poses[-24:, 4:6, :3] + 0.104 * u - c, axis=2))
    opened = float(np.clip((np.percentile(evidence, 85) - 1900) / 9000, 0, 1))
    sustained = float(np.clip((np.median(evidence[-3:]) - 1900) / 9000, 0, 1))
    reward = balance * (0.45 * opened + 0.43 * sustained + 0.12 * np.exp(-reach / 0.143))
    return float(reward), dict(
        appearance=evidence, opened=opened, sustained=sustained, foot_error=float(reach), balance=balance
    )


def trial(out, row, j, k):
    i, v, f, op = row["i"], row["v"], row["f"], row["op"]
    root = out if not v else out / f"shift{v}"
    dst = root / f"{i:06d}" / f"{j:04d}"
    if (dst / "experience.json").exists():
        r = read(dst / "experience.json")
        assert r["params"] == k and r["features"] == f
        return r
    cmd = command(op, f, k)
    n = len(cmd.ref) + 10
    end = at(cmd, "engage")
    looks = set(range(at(cmd, "engage", True), end, 14 if op == "cross" else 19))
    looks.update(range(end, n, 10 if op == "tread" else 35))
    looks.update([at(cmd, key) for key in cmd.phases])
    sig = execute(i, cmd, dst, perturb=offset(i, v) if v else None, looks=looks, ticks=n)
    score, status = feedback(f, op, sig["poses"], cmd, dst)
    rec = dict(
        episode=i,
        variation=v,
        group=op,
        candidate=j,
        reward=score,
        features=f,
        params=k,
        status=status,
        duration=n / 50.0,
    )
    save(dst / "experience.json", rec)
    return rec


def table(rows):
    for op in sorted({q["group"] for q in rows}):
        values = []
        for j in sorted({q["candidate"] for q in rows}):
            s = [q for q in rows if q["candidate"] == j and q["group"] == op]
            values.append((float(round(np.mean([r["reward"] for r in s]), 3)), j, len(s)))
        print(op, sorted(values, reverse=True)[:6], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--adjusted", action="store_true")
    p.add_argument("--count", type=int, default=18)
    a = p.parse_args()
    features = TRAIN / "footwork.json"
    if a.prepare:
        resets = [(i, 0) for i in ids("train") + ids("dev")] + [
            (i, v) for v in [1, 2] for i in training_starts()
        ]
        rows = [q for q in parallel(collect, resets, a.workers) if q]
        save(features, rows)
        for r in rows:
            if r["v"] == 0:
                print(r["i"], r["op"], r.get("error"), r.get("f", {}).get("center"))
    else:
        d = TRAIN / ("stride" if a.adjusted else "foot")
        samples = [r for r in read(features) if "f" in r and r["v"] == 0 and r["i"] in ids("train")]
        jobs = [
            (d, r, j, k)
            for j, k in enumerate((adjusted if a.adjusted else variants)(a.count))
            for r in samples
        ]
        rows = parallel(trial, jobs, a.workers)
        save(d / "summary.json", rows)
        table(rows)
