"""Offline inspection times from open-hand motion in robot-only demonstrations.

The proposal function has no task, image, object, evaluator or simulation input.
An upstroke can also be a withdrawal. Only inspection of the images can tell.
"""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks

from s2b.experience.learn import palms, raw
from s2b.experience.sequence import spans
from s2b.locoman.freeze import checksum
from s2b.model import DT, ROOT
from s2b.rua.rehearse import HUMAN


def proposals(points, pelvis, fingers):
    """Rank open-handed rises by the smaller of local and pelvis-relative height gain, at 50 Hz."""
    n = len(points)
    if points.shape != (n, 2, 3) or pelvis.shape != (n, 3) or fingers.shape != (n, 12):
        raise ValueError("inconsistent robot channel shapes")
    if n < 2 or not all(np.isfinite(x).all() for x in (points, pelvis, fingers)):
        raise ValueError("empty or invalid demonstration")
    p, base = (gaussian_filter1d(x, 4, axis=0) for x in (points, pelvis))
    z = p[:, :, 2]
    relative = z - base[:, None, 2]
    reach = np.linalg.norm(p[:, :, :2] - base[:, None, :2], axis=2)
    curl = gaussian_filter1d(fingers.reshape(n, 2, 6)[:, :, 2:].mean(-1), 4, axis=0)
    candidates = []
    for h in (0, 1):
        for duration in (24, 48):
            end = np.minimum(np.arange(n) + duration, n - 1)
            rise = np.minimum(z[end, h] - z[:, h], relative[end, h] - relative[:, h])
            max_curl = maximum_filter1d(
                curl[:, h], size=duration + 1, origin=-(duration // 2), mode="nearest"
            )
            rise[(max_curl >= 0.41) | (reach[:, h] < 0.23)] = 0
            for start in find_peaks(rise, height=0.10, distance=50)[0]:
                candidates.append((float(rise[start]), int(start), int(end[start]), h))
    selected = []
    for item in sorted(candidates, reverse=True):
        if not any(h == item[3] and abs(start - item[1]) < 50 for _, start, _, h in selected):
            selected.append(item)
    return selected


def schedule(reference, expanded):
    """Match a retained reference to the same path with added holds. Report earliest indices."""
    if len(reference) == 0 or len(expanded) < len(reference):
        raise ValueError("missing reference samples")
    # Identical original neighbors cannot be distinguished from inserted holds.
    steps = np.any(np.diff(expanded, axis=0) != 0, axis=tuple(range(1, expanded.ndim)))
    indices = np.r_[0, np.flatnonzero(steps) + 1]
    if not np.array_equal(expanded[indices], reference):
        raise ValueError("ambiguous or changed reference")
    return indices


def analyze(record):
    episode = int(record["training_episode"])
    if checksum(HUMAN / f"{episode:06d}.npz") != record["training_robot_sha256"]:
        raise ValueError("demonstration provenance mismatch")
    cmd = raw(episode)
    first = round(cmd.phases["prepare"][1] / DT)
    ref = cmd.ref[first:]
    fingers = cmd.fingers[first:]
    windows = proposals(palms(ref), ref[:, 0, :3], fingers)
    mean = fingers.reshape(-1, 2, 6)[:, :, 2:].mean(2)
    return {
        "episode": episode,
        "task": record["task"],
        "robot_samples": len(ref),
        "prepare": first,
        "peak_curl": mean.max(axis=0).tolist(),
        "grip_spans": spans(fingers),
        "windows": [
            {
                "rank": i + 1,
                "side": ["left", "right"][hand],
                "start": a,
                "end": b,
                "start_s": round(a * DT, 2),
                "end_s": round(b * DT, 2),
                "rise_m": round(s, 5),
            }
            for i, (s, a, b, hand) in enumerate(windows)
        ],
    }


def run(workers, name):
    if DT != 0.02:
        raise ValueError("requires the 50 Hz reference")
    root = ROOT / "results/subgoal/continuation/demo_audit"
    dest = root / name
    if dest.parent != root or dest.exists():
        raise ValueError("use an unused child name inside demo_audit")
    source = ROOT / "experience/demonstrations.csv"
    with source.open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    if not records or len({r["training_episode"] for r in records}) != len(records):
        raise ValueError("empty or duplicate demonstration")
    with ProcessPoolExecutor(workers) as pool:
        items = list(pool.map(analyze, records))
    projected = [i for i in items if i["windows"]]
    stats = {
        "demonstrations": len(items),
        "with_candidates": len(projected),
        "tasks_with_candidates": len({i["task"] for i in projected}),
        "candidates": sum(len(i["windows"]) for i in items),
        "per_demo": Counter(len(i["windows"]) for i in items),
        "index_sha256": checksum(source),
        "unit": "robot-motion candidates for visual review, no task outcomes",
    }
    dest.mkdir(parents=True)
    (dest / "motions.json").write_text(json.dumps({"summary": stats, "items": items}, indent=2) + "\n")
    with (dest / "windows.csv").open("w", newline="", encoding="utf-8-sig") as f:
        header = ["episode", "task", "rank", "side", "start", "end", "start_s", "end_s", "rise_m"]
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for item in items:
            for event in item["windows"]:
                writer.writerow({"episode": item["episode"], "task": item["task"], **event})
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="New output directory inside the offline demonstration audit")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.workers, args.name)
