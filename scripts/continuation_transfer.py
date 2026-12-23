"""Cross corrected demonstration tracks with their original training resets, without online model calls."""

import argparse
import csv
import itertools
import multiprocessing as mp
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np

from s2b.agent import save
from s2b.experience import episode, policy, resets
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read
from scripts import experience_live as live
from scripts.continuation_gestures import analyze, schedule
from scripts.experience_audit import verify_camera
from scripts.experience_verify import check_trace
from scripts.locoman_duel import sources
from scripts.replan_report import check_film
from scripts.run_continuation import LOCK, child

BANK = LOCK / "bank"
COMPILE = policy.compile_program


def design(records, anchor, training):
    lookup = {int(row["training_episode"]): row for row in records}
    if len(lookup) != len(records) or anchor not in lookup:
        raise ValueError("missing or duplicate demonstration")
    exemplar = lookup[anchor]
    ids = sorted(k for k, row in lookup.items() if row["instruction"] == exemplar["instruction"])
    if (
        len(ids) < 2
        or not set(ids) <= set(training)
        or any(lookup[i]["task"] != exemplar["task"] for i in ids)
    ):
        raise ValueError("expected multiple training resets of the same instruction")
    return [(reset, source) for reset, source in itertools.product(ids, repeat=2)]


def prepare(record):
    index = int(Path(record["candidate"]).stem.removeprefix("track_"))
    if checksum(BANK / record["candidate"]) != record["candidate_sha256"]:
        raise ValueError("changed demonstration")
    if policy.tracks(BANK)["skills"][index]["instruction"] != record["instruction"]:
        raise ValueError("instruction mismatch")
    decision = {
        "route": "sequence",
        "program": "sequence",
        "skill": index,
        "lessons": policy.library(BANK)["sequence"]["lessons"],
    }
    motion = analyze(record)
    runner = COMPILE(decision, BANK, {})
    with np.load(BANK / record["candidate"], allow_pickle=False) as d:
        mapping = schedule(d["ref"], runner.cmd.ref)
    if len(mapping) != motion["prepare"] + motion["robot_samples"]:
        raise ValueError("inconsistent robot clock")
    views = []
    for c in motion["windows"][:2]:
        ticks = [min(k, motion["robot_samples"] - 1) for k in (c["start"], c["end"], c["end"] + 20)]
        views.append(
            {
                "side": c["side"],
                "rank": c["rank"],
                "samples": mapping[np.asarray(ticks) + motion["prepare"]].tolist(),
            }
        )
    return {**decision, "inspection": views}


def instrument(decision, bank, memory):
    runner = COMPILE(decision, bank, memory)
    # Add observation times only. Stage.__call__ still uses only its original visual anchors.
    for event in decision["inspection"]:
        runner.looks.update(event["samples"])
    return runner


def directory(root, reset, demo):
    return root / f"from_{demo:06d}" / f"{reset:06d}"


def trial(root, reset, demo, decision):
    folder = directory(root, reset, demo)
    if folder.exists() or reset not in resets.ids("train") or demo not in resets.ids("train"):
        raise ValueError("reset outside training or duplicate trial")
    spec = resets.setup(reset)

    def fixed(packet, out, memory, bank):
        text = read(packet / "observation.json")["instruction"]
        if policy.tracks(bank)["skills"][decision["skill"]]["instruction"] != text:
            raise ValueError("unexpected instruction")
        save(out / "decision.json", decision)
        return instrument(decision, bank, memory), decision

    with patch.object(policy, "plan", fixed):
        live.run(spec, folder, {}, BANK, 0, practice=True)
    save(
        folder / "condition.json",
        {
            "mode": "transfer",
            "training_only": True,
            "offset_m": [0, 0],
            "source_demo": demo,
            "reset": reset,
        },
    )
    return checksum(folder / "complete.json")


def review(root, reset, demo, decision, seal):
    from scripts import subgoal_render as film

    folder = directory(root, reset, demo)
    if checksum(folder / "complete.json") != seal:
        raise ValueError("changed run")
    meta = read(folder / "complete.json")
    condition = read(folder / "condition.json")
    if not (
        meta["training"]
        and condition["training_only"]
        and condition["reset"] == reset
        and condition["source_demo"] == demo
        and read(folder / "plan/decision.json") == decision
    ):
        raise ValueError("condition mismatch")
    for key, digest in meta["hashes"].items():
        if checksum(folder / key) != digest:
            raise ValueError(f"changed file {key}")
    record = read(folder / "result.json")
    if record["scene"] != f"demo_{reset:06d}" or not record["valid_trial"]:
        raise ValueError("invalid execution")
    views = verify_camera(folder)
    with patch.object(policy, "compile_program", instrument):
        control = episode.certify(folder, BANK, {})
    proof = check_trace(folder)
    film.NAMES["transfer"] = f"示范 {demo} 迁移"
    film.render(folder)
    check_film(folder / "review.mp4", record["control_steps"])
    output = {
        "seal": seal,
        "views": views,
        "control": control,
        "score": proof,
        "video": checksum(folder / "review.mp4"),
    }
    save(folder / "verify.json", output)
    return output


def run(args):
    root = child(args.name)
    digest_map = sources()
    for path in [
        ROOT / "scripts/continuation_gestures.py",
        BANK / "options.json",
        BANK / "lessons.json",
        BANK / "tracks.json",
        ROOT / "experience/demonstrations.csv",
    ]:
        digest_map[str(path.relative_to(ROOT))] = checksum(path)
    if args.stage == "run":
        if root.exists():
            raise FileExistsError(root)
        with (ROOT / "experience/demonstrations.csv").open(encoding="utf-8-sig") as f:
            records = list(csv.DictReader(f))
        pairs = design(records, args.anchor, resets.ids("train"))
        subset = {s for _, s in pairs}
        choices = {str(s): prepare(r) for r in records if (s := int(r["training_episode"])) in subset}
        root.mkdir(parents=True)
        source = Path(__file__)
        shutil.copyfile(source, root / source.name)
        save(
            root / "manifest.json",
            {
                "training_only": True,
                "model_requests": 0,
                "pairs": pairs,
                "choices": choices,
                "source": checksum(source),
                "dependencies": digest_map,
                "tracker": checksum(ROOT / "checkpoints/g1_o6_grip.onnx"),
            },
        )
    data = read(root / "manifest.json")
    if not data["training_only"] or data["source"] != checksum(Path(__file__)):
        raise ValueError("only replay the documented training experiment")
    if (
        digest_map != data["dependencies"]
        or checksum(ROOT / "checkpoints/g1_o6_grip.onnx") != data["tracker"]
    ):
        raise ValueError("changed comparison inputs")
    jobs = [(root, i, k, data["choices"][str(k)]) for i, k in data["pairs"]]
    dest = root / ("status.json" if args.stage == "run" else "reviews.json")
    if args.stage == "review":
        state = read(root / "status.json")
        if state["errors"] or len(state["completed"]) != len(jobs):
            raise ValueError("incomplete experiment")
        jobs = [(*job, state["completed"][f"{job[1]}_{job[2]}"]) for job in jobs]
    status = {"completed": {}, "errors": {}}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {
            pool.submit(trial if args.stage == "run" else review, *row): f"{row[1]}_{row[2]}"
            for row in jobs
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                status["completed"][key] = future.result()
            except Exception as error:  # noqa: BLE001 - preserve all worker errors for the audit.
                status["errors"][key] = repr(error)
                print("ERROR", key, repr(error), flush=True)
            save(dest.with_suffix(".part"), status)
            os.replace(dest.with_suffix(".part"), dest)
            print(len(status["completed"]), key, flush=True)
    if status["errors"]:
        raise RuntimeError(status["errors"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("stage", choices=("run", "review"))
    p.add_argument(
        "--anchor", type=int, help="Training demonstration to select an instruction for the experiment"
    )
    p.add_argument("--workers", type=int, default=12)
    run(p.parse_args())
