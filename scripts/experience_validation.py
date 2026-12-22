"""Matched fixed-policy controls on independent initialization records. No task checker here."""

import argparse
import fcntl
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np

from s2b.experience import episode
from s2b.experience.batch import batch
from s2b.experience.ground import V1
from s2b.experience.resets import DATA2, ROOT2, ids, index, setup
from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua import client

OUT = ROOT2 / "validation"
SEED = 538261
CONDITIONS = ("base", "objects", "stance")


def offset(i, condition):
    if condition == "base":
        return None
    rng = np.random.default_rng([SEED, i, CONDITIONS.index(condition)])
    angle = rng.uniform(-np.pi, np.pi)
    r = rng.uniform(0.04, 0.07 if condition == "objects" else 0.08)
    dx, dy = map(float, r * np.asarray([np.cos(angle), np.sin(angle)]))
    if condition == "objects":
        return [0.0, 0.0, 0.0, dx, dy]
    if condition == "stance":
        return [dx, dy, float(np.deg2rad(rng.uniform(-8.0, 8.0)))]
    raise ValueError("unrecognized condition")


def plan():
    episodes = [r["validation"][j] for j in range(3) for r in index().values()]
    if len(set(episodes)) != 108:
        raise ValueError("expected 108 independent reset ids")
    return [
        dict(id=j, episode=i, condition=c, offset=offset(i, c))
        for j, (i, c) in enumerate((i, c) for c in CONDITIONS for i in episodes)
    ]


def snapshot():
    bank_root = OUT / "policy"
    batch.locked(bank_root)
    frozen = read(bank_root / "manifest.json")
    previous = read(V1 / "manifest.json")
    for key in ("assets", "model", "sources"):
        if not all(frozen[key].get(name) == value for name, value in previous[key].items()):
            raise ValueError(f"original V1 {key} changed")
    if frozen["versions"] != previous["versions"]:
        raise ValueError("versions differ")
    return dict(
        seed=SEED,
        controller=checksum(bank_root / "manifest.json"),
        previous=checksum(V1 / "manifest.json"),
        split=checksum(DATA2 / "split.json"),
        resets=checksum(DATA2 / "reset_index.json"),
        script=checksum(Path(__file__)),
        pairs=plan(),
    )


def common_plan(other):
    def cached(packet, out, memory, bank):
        # Reuse only the unmodified V1 prefix. Ensure the complete RGB scan, camera and
        # instruction match before sharing it. No V2 information enters V1.
        original = other / "input"
        for name in ("observation.json", "calibration.json", *[p.name for p in original.glob("rgb_*.png")]):
            if checksum(packet / name) != checksum(original / name):
                raise ValueError("mismatched paired inputs")
        shutil.copytree(other / "plan/baseline", out)
        prior = read(out / "decision.json")
        cmd, anchors = client.compile_program(prior, bank)
        return cmd, anchors, prior

    return cached


def path(row):
    return OUT / row["condition"] / f"{row['episode']:06d}"


def verify(dst, spec, baseline):
    report = read(dst / "complete.json")
    d = read(dst / "plan/decision.json")
    meta = read(dst / "environment.json")
    meta["locoman"].pop("translated_free_bodies", None)
    spec["locoman"].pop("translated_free_bodies", None)
    if meta != spec or d["baseline"] != baseline or not report["training"] or report["warmup"] != 20:
        raise ValueError("different reset or policy")
    if report["duration"] != spec["locoman"]["seconds"] or report["scan"] != 185:
        raise ValueError("timing")
    for name, digest in report["hashes"].items():
        if checksum(dst / name) != digest:
            raise ValueError("trace changed")
    return checksum(dst / "complete.json")


def pair(row, port):
    i = row["episode"]
    if i not in ids("validation") or row["offset"] != offset(i, row["condition"]):
        raise ValueError("bad reset id")
    folder = path(row)
    bank = OUT / "policy/bank"
    memory = read(OUT / "policy/relative.json")
    results = {}
    for mode in ("v2", "v1"):
        dst = folder / mode
        spec = setup(i, row["offset"])
        if not (dst / "complete.json").exists():
            if dst.exists():
                raise FileExistsError("inspect interrupted record")
            if mode == "v2":
                episode.run(spec, dst, memory, bank, port, training=True)
            else:
                with patch("s2b.rua.client.plan", common_plan(folder / "v2")):
                    episode.run(spec, dst, memory, bank, port, training=True, baseline=True)
        results[mode] = verify(dst, spec, mode == "v1")
    for name in (
        "plan/baseline/decision.json",
        "input/observation.json",
        "input/rgb_0000.png",
        "environment.json",
    ):
        if checksum(folder / "v1" / name) != checksum(folder / "v2" / name):
            raise ValueError("unmatched pair")
    return results


def run(workers, ports, controller):
    target = OUT / "policy"
    if not target.exists():
        batch.locked(controller)
        target.mkdir()
        for name in ("manifest.json", "relative.json", "schedule.json"):
            shutil.copyfile(controller / name, target / name)
        shutil.copytree(controller / "bank", target / "bank")
    if checksum(target / "manifest.json") != checksum(controller / "manifest.json"):
        raise ValueError("changed paired control manifest")
    manifest = snapshot()
    lock = OUT / "manifest.json"
    if lock.exists() and read(lock) != manifest:
        raise ValueError("different holdout design")
    if (OUT / "sealed.json").exists():
        print("already sealed")
        return
    if not lock.exists():
        batch.atomic(lock, manifest)
    task = manifest["pairs"]
    start = time.monotonic()
    errors = {}
    done = {}
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(pair, row, ports[row["id"] % len(ports)]): row["id"] for row in task}
        for f in as_completed(jobs):
            i = jobs[f]
            try:
                done[str(i)] = f.result()
            except Exception:
                errors[str(i)] = traceback.format_exc()
                print("error", i, errors[str(i)][-1000:], flush=True)
            status = dict(
                pairs=len(done), total=len(task), errors=errors, seconds=round(time.monotonic() - start, 2)
            )
            batch.atomic(OUT / "status.json", status)
            if len(done) % 5 == 0 or len(done) in (1, len(task)):
                print(len(done), len(task), status["seconds"], len(errors), flush=True)
    if errors or len(done) != 324 or snapshot() != manifest:
        raise ValueError("incomplete pairs")
    batch.atomic(
        OUT / "sealed.json",
        dict(manifest=checksum(lock), pairs=dict(sorted(done.items())), created=batch.utc()),
    )
    print(checksum(OUT / "sealed.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--ports", type=int, nargs="+", default=list(range(18700, 18708)))
    p.add_argument("--controller", type=Path, default=batch.DEFAULT)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.workers, a.ports, a.controller)
