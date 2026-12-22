"""Cross-load practice. Each candidate is run without change across all wide grasps."""

import argparse

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from .bilateral import trial
from .coupling import at
from .enclose import contact, hands
from .practice import load_command, load_signal, parallel
from .resets import TRAIN, ids
from .shifts import offset


def configurations():
    basic = list(read(TRAIN / "enclose/summary.json"))
    shared = []
    for option in (0, 6, 8, 12, 4, 2, 10):
        k = next(r["params"] for r in basic if r["candidate"] == option and r["params"]["style"] == "clamp")
        shared.append(dict(k, transfer=True, land=0.65))
    shared.append(dict(shared[1], hold=0.0, clear=0.142, land=0.98, stand=0.015))
    return shared


def rest_score(path, record):
    cmd = load_command(path)
    data = load_signal(path)
    k = record["params"]
    f = record["features"]
    pose = data["poses"]
    hook = k["style"] != "clamp"
    c, w = contact(f, k["style"])
    p = hands(pose, hook)
    nominal = hands(data["reference"], hook)
    z = pose[:, 0, 2]
    grip = record["quality"]
    end = at(cmd, "position") if "position" in cmd.phases else at(cmd, "observe")
    start = at(cmd, "steady")
    actual = p[start : end + 1]
    sep = np.linalg.norm(actual[:, 0] - actual[:, 1], axis=1)
    aim = nominal[start : end + 1]
    expected = np.linalg.norm(aim[:, 0] - aim[:, 1], axis=1)
    if hook:
        lag = (data["requests"] - data["fingers"])[start : end + 1].reshape(-1, 2, 6)
        load = np.min(np.mean(abs(lag[:, :, 2:]), 2), 1)
        stall = np.clip((np.percentile(load, 14) - 0.001) / 0.016, 0.0, 1.0)
    else:
        stall = np.clip((np.percentile(sep - expected, 15) - 0.012) / 0.043, 0.0, 1.0)
    grip_error = np.median(abs(sep - w))
    level = np.median(abs(actual[:, 0, 2] - actual[:, 1, 2]))
    retention = float(0.65 * stall + 0.18 * np.exp(-grip_error / 0.056) + 0.17 * np.exp(-level / 0.074))
    still = float(np.clip((np.min(z[start:]) - 0.17) / 0.24, 0.0, 1.0))
    state = dict(
        retention=retention, stall=float(stall), gap=float(np.median(sep)), level=float(level), balance=still
    )
    if "position" in cmd.phases:
        where = p[end].mean(0)
        ahead = np.array(f["goal"]) - where
        xy = float(np.linalg.norm(ahead[:2]))
        lift = float(where[2] - f["goal"][2] - (c[2] - f["support"]))
        place = float(np.exp(-max(0.0, xy - 0.055) / 0.19) * np.exp(-max(0.0, abs(lift) - 0.05) / 0.175))
        state.update(palm=where.tolist(), xy=xy, clearance=lift, place=place)
    elif f["role"] == "carry":
        travel = float(np.linalg.norm(pose[start, 0, :2] - pose[end, 0, :2]))
        place = min(1.0, travel / 1.03)
        state.update(travel=travel, place=place)
    else:
        place = float(np.clip((actual[-1, :, 2].mean() - c[2]) / 0.31, 0.0, 1.0))
        state.update(place=place)
    reward = still * (0.24 * grip + 0.42 * min(grip, retention) + 0.34 * min(grip, retention) * place)
    return dict(record, conveyance=state, reward=float(reward))


def assess(out, i, v, j, f, k):
    root = out if not v else out / f"shift{v}"
    r = trial(root, i, j, f, k, perturb=offset(i, v) if v else None)
    return dict(rest_score(root / f"{i:06d}" / f"{j:04d}", r), variation=v)


def jobs(out, candidates, parts=("train",), variations=(0,)):
    rows = read(TRAIN / "perception.json")
    samples = [i for part in parts for i in ids(part)]
    for j, k in enumerate(candidates):
        for row in rows:
            if row["op"] != "wide" or row["i"] not in samples or row["v"] not in variations:
                continue
            yield out, row["i"], row["v"], j, row["features"], k


def totals(rows):
    for j in sorted({r["candidate"] for r in rows}):
        by_type = {}
        for r in rows:
            if r["candidate"] == j:
                by_type.setdefault(r["group"], []).append(r["reward"])
        print(j, {g: round(float(np.mean(x)), 3) for g, x in by_type.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--dest", default="convey")
    a = p.parse_args()
    dst = TRAIN / a.dest
    rows = parallel(assess, jobs(dst, configurations()), a.workers)
    save(dst / "summary.json", rows)
    totals(rows)
