"""Trace all 216 source demonstrations to the two banks without reading evaluation outcomes."""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from s2b.experience.library import PUBLIC
from s2b.experience.resets import DATA2, TRAIN, ids, index
from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua.rehearse import HUMAN


def example(task, i, j, first, tracks, tracking, candidate):
    stem = HUMAN / f"{i:06d}"
    info = read(stem.with_suffix(".json"))
    source = stem.with_suffix(".npz")
    if (
        checksum(source) != info["hash"]
        or info["index"] != i
        or "/".join(Path(info["source"]).parts[2:4]) != task
    ):
        raise ValueError("changed demonstration")
    with np.load(source, allow_pickle=False) as data:
        n = len(data["times"])
        if (
            set(data.files) != {"times", "angles", "root", "joints"}
            or data["root"].shape != (n, 7)
            or data["angles"].shape != (n, 43)
        ):
            raise ValueError("unexpected demonstration channel")
    if first[j]["instruction"] != info["instruction"] or tracks[j]["instruction"] != info["instruction"]:
        raise ValueError("inconsistent retrieval instruction")
    if [item["round"] for item in tracking[i]["history"]] != list(range(6)):
        raise ValueError("missing a tracking round")
    if candidate[i]["best"] != tracking[i]["best"] or candidate[i]["confidence"] != tracks[j]["confidence"]:
        raise ValueError("different retained iteration")
    raw = TRAIN / "bank" / f"{j:04d}.npz"
    track = TRAIN / "bank" / f"track_{j:04d}.npz"
    chosen = TRAIN / "candidate" / f"{i:06d}" / "program.npz"
    with (
        np.load(raw, allow_pickle=False) as a,
        np.load(track, allow_pickle=False) as b,
        np.load(chosen, allow_pickle=False) as c,
    ):
        for doc in [a, b]:
            if doc["ref"].shape[1:] != (6, 7) or doc["fingers"].shape != (len(doc["ref"]), 12):
                raise ValueError("invalid G1 or O6 reference")
        for name in ("ref", "fingers"):
            np.testing.assert_array_equal(b[name], c[name])
        if b["gray"].shape != (len(b["frames"]), 376, 672):
            raise ValueError("unexpected visual anchor shape")
    return dict(
        task=task,
        instruction=info["instruction"],
        training_episode=i,
        corrective_runs=5,
        retained_round=candidate[i]["best"],
        training_robot_sha256=info["hash"],
        source=info["source"],
        reference=raw.name,
        reference_sha256=checksum(raw),
        candidate=track.name,
        candidate_sha256=checksum(track),
    )


def main():
    split = index()
    demos = ids("train")
    if not (
        len(split) == 36
        and len(demos) == len(set(demos)) == 216
        and set(demos) == set(read(HUMAN / "index.json")["selected"])
    ):
        raise ValueError("unexpected training set")
    extra = ids("dev") + ids("validation")
    if len(set(demos + extra)) != 432:
        raise ValueError("training split overlap")
    if checksum(DATA2 / "split.json") != read(TRAIN / "provenance.json")["split"]:
        raise ValueError("changed split")
    tasks = {i: k for k, v in split.items() for i in v["train"]}
    for item in split.values():
        if [len(item[k]) for k in ("train", "dev", "validation")] != [6, 3, 3]:
            raise ValueError("incomplete training task")
    first = read(TRAIN / "bank/bank.json")["skills"]
    tracks = read(TRAIN / "bank/tracks.json")["skills"]
    tracking = {x["episode"]: x for x in read(TRAIN / "tracking/summary.json")}
    candidate = {x["episode"]: x for x in read(TRAIN / "candidate/summary.json")}
    if not len(first) == len(tracks) == len(tracking) == len(candidate) == 216:
        raise ValueError("incomplete bank")
    with ThreadPoolExecutor(5) as pool:
        jobs = [
            pool.submit(example, tasks[i], i, j, first, tracks, tracking, candidate)
            for j, i in enumerate(demos)
        ]
        rows = [f.result() for f in jobs]
    with (PUBLIC / "demonstrations.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Verified",
        len(split),
        "tasks",
        len(rows),
        "demonstrations",
        sum(r["corrective_runs"] for r in rows),
        "feedback runs",
        flush=True,
    )


if __name__ == "__main__":
    main()
