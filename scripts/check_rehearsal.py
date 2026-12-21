"""Rebuild selection from recorded local sensor feedback and compare wrist paths against fixed targets."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from s2b.locoman.freeze import checksum
from s2b.model import DT, ROOT
from s2b.onboard.reflect import read
from s2b.rua import batch, rehearse
from s2b.rua.retarget import build, descriptor, extract


def source(base, row):
    i = row["episode"]
    trial = row["trial"]
    if trial == 0:
        return base / "raw" / f"{i:06d}"
    if trial == 4:
        return base / "iterate" / f"{i:06d}"
    return base / "probe" / f"{i:06d}_{trial}"


def wrist_p75(actual, reference):
    return float(np.percentile(np.linalg.norm(actual[:, 2:4, :3] - reference[:, 2:4, :3], axis=-1), 75))


def check(job):
    base, bank, index, rows, item = job
    human = rehearse.HUMAN / f"{rows[0]['episode']:06d}"
    clip = extract(human.with_suffix(".npz"))
    if item["instruction"] != read(human.with_suffix(".json"))["instruction"]:
        raise ValueError("instruction mismatch")
    descriptor_in_bank = np.load(bank / "descriptors.npy", mmap_mode="r", allow_pickle=False)[index]
    np.testing.assert_array_equal(
        descriptor_in_bank, descriptor(np.asarray(Image.open(human.with_suffix(".png")).convert("RGB")))
    )
    if checksum(bank / f"{index:04d}.views.npz") != checksum(
        ROOT / "data/rua/demo_views" / f"{rows[0]['episode']:06d}.npz"
    ):
        raise ValueError("visual anchors changed")
    chosen = max(rows, key=lambda r: r["confidence"])
    pre = max((r for r in rows if r["trial"] != 4), key=lambda r: r["confidence"])
    first = next(r for r in rows if r["trial"] == 0)
    fixed = {}
    for row in rows:
        log = source(base, row)
        cmd = build(*clip, **row["params"])
        prior = cmd.ref[:-1].copy()
        if row["trial"] == 4:
            if base / row["prior"] != source(base, pre):
                raise ValueError("different parent")
            rehearse.compensate(cmd, source(base, pre))
        with np.load(log / "feedback.npz", allow_pickle=False) as fb:
            if set(fb.files) != {"poses", "reference", "fingers", "requests"}:
                raise ValueError("unexpected field")
            data = {name: fb[name] for name in fb.files}
        np.testing.assert_array_equal(cmd.ref[:-1], data["reference"])
        np.testing.assert_array_equal(cmd.fingers[:-1], data["requests"])
        evidence = rehearse.objective(data["poses"], data["reference"], data["fingers"], data["requests"])
        if any(row[k] != value for k, value in evidence.items()):
            raise ValueError("different local score")
        fixed[row["trial"]] = wrist_p75(data["poses"], prior)
        if row == chosen:
            with np.load(bank / f"{index:04d}.npz", allow_pickle=False) as output:
                np.testing.assert_array_equal(output["ref"], cmd.ref)
                np.testing.assert_array_equal(output["fingers"], cmd.fingers)
            if (
                item["parameters"] != row["params"]
                or item["confidence"] != row["confidence"]
                or item["lead"] != round(cmd.phases["prepare"][1] / DT)
            ):
                raise ValueError("bank metadata mismatch")
    return dict(
        index=index,
        selected=chosen,
        attempts=len(rows),
        base=first["palm_p75"],
        before=pre["palm_p75"],
        probe_selected=int(pre["trial"] > 0),
        after=chosen["palm_p75"],
        iterate_against_previous=fixed[4],
        selected_against_previous=fixed[chosen["trial"]],
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, default=Path("results/rua"))
    a.add_argument("--workers", type=int, default=10)
    args = a.parse_args()
    base = args.root / "training"
    bank = args.root / "pass1/bank"
    entries = read(bank / "bank.json")["skills"]
    rows = read(base / "history.json")
    by_id = {}
    for r in rows:
        by_id.setdefault(r["episode"], []).append(r)
    ids = sorted(by_id)
    if len(ids) != len(entries):
        raise ValueError("incomplete bank")
    jobs = [(base, bank, i, by_id[num], entries[i]) for i, num in enumerate(ids)]
    with ProcessPoolExecutor(args.workers) as pool:
        verified = list(pool.map(check, jobs))
    if [v["selected"] for v in verified] != read(base / "provenance.json"):
        raise ValueError("selection mismatch")
    medians = {
        k: float(np.median([v[k] for v in verified]))
        for k in ["base", "before", "after", "iterate_against_previous", "selected_against_previous"]
    }
    result = dict(
        exact=True,
        attempts=sum(r["attempts"] for r in verified),
        skills=len(verified),
        selected_by_probe_before_feedback=sum(v["probe_selected"] for v in verified),
        final_sources=dict(Counter(r["selected"]["trial"] for r in verified)),
        median_wrist_p75_m=medians,
        fixed_target_improved_all=sum(v["iterate_against_previous"] < v["before"] for v in verified),
        fixed_target_improved_selected=sum(v["selected_against_previous"] < v["before"] for v in verified),
    )
    batch.atomic(args.root / "training_audit.json", result)
    print(result)


if __name__ == "__main__":
    main()
