"""One fresh LocoMan-Base RUA Pass@1. The publisher's loop makes every termination decision."""

import argparse
import contextlib
import fcntl
import io
import json
import subprocess
import time
import traceback
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from s2b.experience.batch import batch
from s2b.experience.batch import sources as policy_sources
from s2b.experience.resets import TRAIN
from s2b.locoman.freeze import checksum
from s2b.locoman.scene import DATA, WARMUP, load_task_timeouts
from s2b.model import DT, ROOT
from s2b.onboard.memory import validate
from s2b.onboard.reflect import read
from s2b.rua import backend
from scripts.experience_upstream import DEST, SRC, load

BASE = ROOT / "results/rua_live"
RUN = BASE / "pass1"
PREFIX = "LocoMan-Base MuJoCo, local G1 + O6, Sparse5, RUA Pass@1"
UPSTREAM = read(SRC)


def sources():
    paths = [
        SRC,
        *(DEST / key for key in UPSTREAM["files"]),
        *(ROOT / "scripts" / f"experience_{key}.py" for key in ("upstream", "live", "rua")),
    ]
    return {**policy_sources(), **{str(p.relative_to(ROOT)): checksum(p) for p in paths}}


def valid_schedule(schedule):
    if len(schedule) != 720 or [r["id"] for r in schedule] != list(range(720)):
        raise ValueError("expected one attempt for each of 720 different cases")
    keys = [(r["task"], r["scene"]) for r in schedule]
    tasks = Counter(k[0] for k in keys)
    if len(tasks) != 36 or any(v != 20 for v in tasks.values()) or len(set(keys)) != 720:
        raise ValueError("expected 36 distinct tasks and 20 distinct scenes per task")
    times = load_task_timeouts(DATA, "sonic_1_1")
    if set(times["seconds"]) != set(tasks) or any(
        r["seconds"] != times["seconds"][r["task"]] for r in schedule
    ):
        raise ValueError("incorrect deadline")
    if keys != backend.cases():
        raise ValueError("unexpected scene order")
    return times["sha256"]


def locked(root):
    load()
    batch.sources = sources
    plan = read(root / "manifest.json")
    schedule = batch.locked(root)
    if (
        plan.get("official_revision") != UPSTREAM["revision"]
        or plan["attempts"] != 1
        or plan["timeouts_sha256"] != valid_schedule(schedule)
    ):
        raise ValueError("not a frozen live Pass@1")
    return schedule


def freeze(root, training, relative, preflight, model_dir, reference=None):
    load()
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    revision = git.stdout.strip() if git.returncode == 0 else "see source hashes"
    batch.sources = sources
    with contextlib.redirect_stdout(io.StringIO()):
        batch.freeze(root, training, relative, preflight, model_dir)
    path = root / "manifest.json"
    manifest = read(path)
    if reference is not None:
        prior = read(reference)
        for k in ("assets", "model", "versions", "dataset", "preflight_sha256", "provenance_sha256"):
            if prior[k] != manifest[k]:
                raise ValueError(f"different frozen {k}")
        if not all(manifest["sources"].get(k) == v for k, v in prior["sources"].items()):
            raise ValueError("frozen controller changed")
        manifest.update(reference_manifest=checksum(reference), policy_revision=prior["code"])
    schedule = read(root / "schedule.json")
    manifest.update(
        name=PREFIX,
        code=revision,
        official_revision=UPSTREAM["revision"],
        timeouts_sha256=valid_schedule(schedule),
        scoring="Unmodified upstream warmup, run_loop, task checkers and metrics.build_summary. Aggregate after all attempts.",
        adaptations=[
            "G1 + LinkerHand O6 robot and standing pose",
            "Sparse5 and continuous finger servo in place of SONIC",
            "event-sampled calibrated MuJoCo left RGB and onboard proprioception",
        ],
        reset="dataset root x, y, yaw with G1 + O6 joint configuration",
        development_overlap=sum(r["development_overlap"] for r in schedule),
        treatment="No retries, no continuations, no prior model responses or prior outcomes. Pass@5 and Pass@10 unmeasured.",
        exec_steps=1,
        fall_height=0.4,
        fall_hold_s=0.5,
        max_object_speed=0.05,
        success_hold_s=0.0,
        position_tolerance=None,
        continue_after_success=False,
        physics_hz=2000,
    )
    batch.atomic(path, manifest)
    locked(root)
    print("Frozen", checksum(path), manifest["code"], len(schedule), "scenes", flush=True)


def verify(root, row, deep=True):
    dst = batch.folder(root, row)
    meta = read(dst / "complete.json")
    result = read(dst / "result.json")
    spec = read(dst / "environment.json")
    if spec["locoman"] != {k: v for k, v in row.items() if k not in ("id", "development_overlap")}:
        raise ValueError("unexpected episode")
    if any(result[k] != v for k, v in spec["locoman"].items()):
        raise ValueError("wrong result identity")
    n = result["control_steps"]
    if (
        meta["training"]
        or meta["warmup"] != WARMUP
        or meta["duration"] != n * DT
        or not 0 < n <= round(row["seconds"] / DT)
        or result["sim_seconds"] != n * DT
        or result["physics_steps"] != 40 * n
        or result["chunks"] != n
        or result["feet_on_floor_after_warmup"] != [True, True]
        or result["exec_steps"] != 1
    ):
        raise ValueError("wrong trial duration or standing support")
    if not result["valid_trial"] or result["status"] not in ("success", "fail"):
        raise ValueError("unexpected upstream result")
    if result["persistent"] and result["status"] == "success" and n != round(row["seconds"] / DT):
        raise ValueError("early termination for persistent success")
    files = meta["hashes"]
    if not {
        "archive.npz",
        "local.npz",
        "result.json",
        "environment.json",
        "timing.npz",
        "chunks/000000_observation.npz",
    } <= set(files):
        raise ValueError("incomplete episode archive")
    for name in files if deep else ("result.json", "environment.json"):
        if checksum(dst / name) != files[name]:
            raise ValueError(f"changed file {dst / name}")
    return checksum(dst / "complete.json")


def one(root, row, port):
    from scripts.experience_live import run

    dst = batch.folder(root, row)
    if dst.exists():
        raise FileExistsError(f"attempt already started {dst}")
    spec = backend.setup(row["task"], row["scene"])
    if not all(row[k] == v for k, v in spec["locoman"].items()):
        raise ValueError("reset changed")
    run(spec, dst, validate(read(root / "relative.json")), root / "bank", port)
    return verify(root, row)


def endpoints(root, ports, model_dir):
    for key, digest in read(root / "manifest.json")["model"].items():
        if checksum(model_dir / key) != digest:
            raise ValueError("VLM changed")
    for port in ports:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=15) as response:
            if json.load(response)["status"] != "ok":
                raise RuntimeError("VLM unavailable")


def summarize(root):
    _, metrics, _ = load()
    schedule = locked(root)
    status = read(root / "status.json")
    errors = status["errors"]
    if status["completed"] + len(errors) != len(schedule):
        raise ValueError("will not summarize an incomplete schedule")
    if errors:
        checks = read(root / "interrupted.json")["episodes"]
    else:
        checks = batch.sealed(root)
    episodes = []
    for row in schedule:
        key = str(row["id"])
        if key in errors:
            item = dict(
                task=row["task"],
                scene=row["scene"],
                status="error",
                valid_trial=False,
                reason="pipeline_error",
                error=errors[key],
            )
        else:
            if checks[key] != verify(root, row, deep=False):
                raise ValueError("trial changed since seal")
            item = read(batch.folder(root, row) / "result.json")
        episodes.append(item)
    report = metrics.build_summary(episodes, len(schedule))
    if (root / "summary.json").exists():
        if report != read(root / "summary.json"):
            raise ValueError("upstream summary changed")
    else:
        metrics.save_summary(root, report)
    if (root / "metrics.txt").read_text() != metrics.format_summary(report) + "\n":
        raise ValueError("upstream metrics.txt changed")
    print(metrics.format_summary(report), flush=True)
    return report


def control(root, workers, ports, model_dir):
    if any(
        (root / name).exists()
        for name in ("episodes", "status.json", "sealed.json", "summary.json", "interrupted.json")
    ):
        raise FileExistsError("single attempt only. Use 'summary' to verify an existing run.")
    schedule = locked(root)
    endpoints(root, ports, model_dir)
    from scripts.experience_live import official

    if official is not load()[0]:
        raise ValueError("scheduler identity changed")
    started = batch.utc()
    start = time.monotonic()
    checks, errors = {}, {}

    def status():
        batch.atomic(
            root / "status.json",
            dict(
                started=started,
                updated=batch.utc(),
                workers=workers,
                seconds=round(time.monotonic() - start, 2),
                planned=len(schedule),
                completed=len(checks),
                errors=errors,
            ),
        )

    status()
    print("Live Pass@1", started, workers, "workers", ports, flush=True)
    with ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(one, root, r, ports[r["id"] % len(ports)]): str(r["id"]) for r in schedule}
        for done in as_completed(pending):
            key = pending[done]
            try:
                checks[key] = done.result()
            except Exception:
                errors[key] = traceback.format_exc()
                print("ERROR", key, errors[key][-900:], flush=True)
            status()
            if (len(checks) + len(errors)) % 5 == 0:
                print(
                    len(checks),
                    len(schedule),
                    round(time.monotonic() - start, 2),
                    "errors",
                    len(errors),
                    flush=True,
                )
    locked(root)
    name = "interrupted.json" if errors else "sealed.json"
    batch.atomic(
        root / name,
        dict(
            created=batch.utc(),
            manifest=checksum(root / "manifest.json"),
            episodes={k: checks[k] for k in sorted(checks, key=int)},
        ),
    )
    print(name, checksum(root / name), flush=True)
    summarize(root)
    if errors:
        raise RuntimeError("infrastructure errors. No automatic retries.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "control", "both", "summary"])
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--training", type=Path, default=TRAIN)
    parser.add_argument("--relative", type=Path, default=ROOT / "examples/onboard/frozen.json")
    parser.add_argument("--preflight", type=Path, default=ROOT / "results/rua/preflight_final.json")
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--ports", type=int, nargs="+", default=[18700])
    a = parser.parse_args()
    if a.stage != "summary" and not a.model_dir:
        parser.error("--model-dir required for control or freezing")
    if a.workers < 1:
        parser.error("need at least one worker")
    root = a.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.stage in ("freeze", "both"):
            freeze(root, a.training, a.relative, a.preflight, a.model_dir, a.reference_manifest)
        if a.stage in ("control", "both"):
            control(root, a.workers, a.ports, a.model_dir)
        if a.stage == "summary":
            summarize(root)


if __name__ == "__main__":
    main()
