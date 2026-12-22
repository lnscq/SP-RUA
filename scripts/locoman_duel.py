"""Paired local LocoMan-Base evaluation. Single independent live attempt per model and reset."""

import argparse
import csv
import fcntl
import multiprocessing
import os
import subprocess
import time
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read
from s2b.rua import labels
from scripts import experience_rua as rua
from scripts.codex_vision import ASTRA
from scripts.duel_policy import ARMS, trial
from scripts.experience_upstream import load
from scripts.subgoal_live import STORE

batch = rua.batch
SCENES = tuple(f"scene_{i:02d}" for i in range(10))


def subset(full):
    rows = [r for r in full if r["scene"] in SCENES]
    counts = Counter(r["task"] for r in rows)
    if (
        len(counts) != 36
        or set(counts.values()) != {10}
        or len({(r["task"], r["scene"]) for r in rows}) != 360
        or len({r["id"] for r in rows}) != 360
        or any(r["development_overlap"] for r in rows)
    ):
        raise ValueError("expected 36 tasks with ten unique nondevelopment starts each")
    return rows


def sources():
    files = [p for p in (ROOT / "s2b").rglob("*.py")]
    files += [
        ROOT / "scripts" / name
        for name in (
            "codex_vision.py",
            "duel_policy.py",
            "locoman_duel.py",
            "locoman_duel.sh",
            "subgoal_live.py",
            "subgoal_render.py",
            "subgoal_report.py",
            "subgoal_compare.py",
            "experience_verify.py",
            "replan_report.py",
            "render.py",
            "serve_local.sh",
        )
    ]
    return {**rua.sources(), **{str(p.relative_to(ROOT)): checksum(p) for p in sorted(files)}}


def freeze(root, ports, model_dir, workers):
    if any((root / name).exists() for name in (*ARMS, "manifest.json", "status.json", "schedule.json")):
        raise FileExistsError("a run must use a new directory")
    load()
    ref = rua.RUN
    original = read(ref / "manifest.json")
    full = read(ref / "schedule.json")
    if (
        rua.valid_schedule(full) != original["timeouts_sha256"]
        or original["official_revision"] != rua.UPSTREAM["revision"]
        or batch.versions() != original["versions"]
        or batch.assets(ref) != original["assets"]
    ):
        raise ValueError("incompatible scheduler, environment or policy assets")
    rows = subset(full)
    rua.endpoints(ref, ports, model_dir)
    batch.atomic(root / "schedule.json", rows)
    manifest = {
        k: original[k]
        for k in (
            "dataset",
            "official_revision",
            "timeouts_sha256",
            "versions",
            "adaptations",
            "reset",
            "observations",
            "exec_steps",
            "fall_height",
            "fall_hold_s",
            "physics_hz",
            "control_dt_s",
            "continue_after_success",
            "warmup_ticks",
            "timing",
            "examples",
            "training_attempts",
        )
    }
    manifest.update(
        name="LocoMan-Base matched subset, G1 + O6 and Sparse5",
        created=batch.utc(),
        source_hashes=sources(),
        source_manifest=checksum(ref / "manifest.json"),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        library=str(ref.relative_to(ROOT)),
        schedule_sha256=checksum(root / "schedule.json"),
        policy="repair",
        arms=ARMS,
        scenes=SCENES,
        task_count=36,
        attempts=1,
        runs_per_arm=len(rows),
        total_runs=len(rows) * len(ARMS),
        workers=workers,
        qwen=original["model"],
        astra=ASTRA,
        cli=subprocess.check_output(["codex", "--version"], text=True).strip(),
        sampling="scene_00..09 for every task. Independent DSL, grounding, subgoal and review. No cross-arm replies.",
        scoring="Upstream synchronous run_loop and metrics.build_summary separately per arm, Pass@1. No task retries.",
    )
    batch.atomic(root / "manifest.json", manifest)
    for arm in ARMS:
        (root / arm / "episodes").mkdir(parents=True)
    return rows


def review(folder):
    from scripts.experience_verify import check_trace
    from scripts.replan_report import check_film
    from scripts.subgoal_render import render

    render(folder)
    video = folder / "review.mp4"
    check_film(video, read(folder / "result.json")["control_steps"])
    batch.atomic(folder / "rescore.json", check_trace(folder))
    return checksum(video)


def compare(root, row):
    import cv2

    from scripts.subgoal_compare import compose

    folders = [batch.folder(root / a, row) for a in ARMS]
    path = film_path(root, row)
    compose(folders, path)
    n = max(read(p / "result.json")["control_steps"] for p in folders)
    capture = cv2.VideoCapture(str(path))
    try:
        if (
            not capture.isOpened()
            or capture.get(cv2.CAP_PROP_FPS) != 12.5
            or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != (n + 3) // 4
        ):
            raise ValueError("truncated comparison")
    finally:
        capture.release()
    return checksum(path)


def film_path(root, row):
    return root / "pairs" / row["task"] / (row["scene"] + ".mp4")


def outcome(qwen, astra):
    if qwen["initial"] != astra["initial"] or len(qwen["initial"]) != 6:
        raise ValueError("different initial environment, calibration or scan RGB")
    q, a = (x["status"] == "success" for x in (qwen, astra))
    return ("both_fail", "astra_only", "qwen_only", "both_pass")[2 * int(q) + int(a)]


def write_index(root, rows, done, pairs, films):
    path = root / "comparison.csv"
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "task",
                "name",
                "scene",
                "qwen",
                "astra",
                "paired_result",
                "qwen_score",
                "astra_score",
                "video",
            ]
        )
        for row in rows:
            i = row["id"]
            q, a = (done[arm].get(i, {}) for arm in ARMS)
            writer.writerow(
                [
                    i,
                    row["task"],
                    labels.title(row["task"]),
                    row["scene"],
                    q.get("status"),
                    a.get("status"),
                    pairs.get(i),
                    q.get("score"),
                    a.get("score"),
                    str(film_path(root, row).relative_to(root)) if i in films else "",
                ]
            )
    tmp.replace(path)


def report(root, rows, done, errors):
    _, metrics, _ = load()
    for arm in ARMS:
        episodes = []
        for row in rows:
            i = row["id"]
            if i in done[arm]:
                if done[arm][i]["seal"] != rua.verify(root / arm, row, deep=False):
                    raise ValueError("modified result")
                item = read(batch.folder(root / arm, row) / "result.json")
            else:
                item = {
                    "task": row["task"],
                    "scene": row["scene"],
                    "status": "error",
                    "valid_trial": False,
                    "reason": "pipeline_error",
                    "error": errors[f"{arm}/{i}"],
                }
            episodes.append(item)
        summary = metrics.build_summary(episodes, len(rows))
        metrics.save_summary(root / arm, summary)
        print(arm, metrics.format_summary(summary), flush=True)


def execute(args, root):
    workers = {"qwen": len(args.ports), "astra": args.astra_workers}
    rows = freeze(root, args.ports, args.model_dir, workers)
    start = time.monotonic()
    started = batch.utc()
    done, reviewed = ({a: {} for a in ARMS} for _ in range(2))
    errors, pairs, films, post_errors = {}, {}, {}, {}
    running = {a: iter(rows) for a in ARMS}
    futures = {}

    def state(stage):
        batch.atomic(
            root / "status.json",
            {
                "started": started,
                "updated": batch.utc(),
                "stage": stage,
                "seconds": round(time.monotonic() - start, 1),
                "pid": os.getpid(),
                "workers": workers,
                "planned": 2 * len(rows),
                "planned_per_arm": len(rows),
                "completed": sum(map(len, done.values())),
                "arms": {
                    a: {
                        "completed": len(done[a]),
                        "videos": len(reviewed[a]),
                        "live_requests": sum(len(v["calls"]) for v in done[a].values()),
                    }
                    for a in ARMS
                },
                "paired": len(pairs),
                "paired_counts": Counter(pairs.values()),
                "paired_videos": len(films),
                "errors": errors,
                "post_errors": post_errors,
            },
        )

    state("running")
    write_index(root, rows, done, pairs, films)
    print(started, "frozen", checksum(root / "manifest.json"), workers, flush=True)
    ctx = multiprocessing.get_context("spawn")
    with ExitStack() as stack:

        def pool(size):
            return stack.enter_context(ProcessPoolExecutor(size, mp_context=ctx))

        pools = {a: pool(workers[a]) for a in ARMS}
        renderers = pool(args.render_workers)
        comparators = pool(3)

        def submit(arm, port):
            row = next(running[arm], None)
            if row is not None:
                future = pools[arm].submit(trial, root, arm, row, port)
                futures[future] = ("trial", arm, row, port)

        for port in args.ports:
            submit("qwen", port)
        for _ in range(workers["astra"]):
            submit("astra", 0)
        while futures:
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for job in finished:
                kind, arm, row, port = futures.pop(job)
                i = row["id"]
                key = f"{arm}/{i}"
                try:
                    value = job.result()
                except Exception:  # noqa: BLE001 - a failed worker must not erase other trials
                    message = traceback.format_exc()
                    if kind == "trial":
                        errors[key] = message
                    else:
                        post_errors[f"{kind}/{key}"] = message
                    print("ERROR", kind, key, message[-1200:], flush=True)
                else:
                    if kind == "trial":
                        done[arm][i] = value
                        folder = batch.folder(root / arm, row)
                        batch.atomic(folder / "audit.json", value)
                        futures[renderers.submit(review, folder)] = ("review", arm, row, None)
                        if all(i in done[a] for a in ARMS):
                            try:
                                pairs[i] = outcome(*(done[a][i] for a in ARMS))
                            except ValueError as exc:
                                post_errors[f"pair/{i}"] = str(exc)
                        print(
                            batch.utc(),
                            arm,
                            i,
                            len(done[arm]),
                            "checked requests",
                            len(value["calls"]),
                            flush=True,
                        )
                    elif kind == "review":
                        reviewed[arm][i] = value
                        if i in pairs and all(i in reviewed[a] for a in ARMS):
                            futures[comparators.submit(compare, root, row)] = ("compare", "both", row, None)
                    else:
                        films[i] = value
                if kind == "trial":
                    submit(arm, port)
            state("running")
            write_index(root, rows, done, pairs, films)
    report(root, rows, done, errors)
    original = read(rua.RUN / "manifest.json")
    meta = read(root / "manifest.json")
    if (
        sources() != meta["source_hashes"]
        or batch.assets(rua.RUN) != original["assets"]
        or checksum(root / "schedule.json") != meta["schedule_sha256"]
    ):
        raise RuntimeError("source, schedule or bank modified during evaluation")
    batch.atomic(
        root / "sealed.json",
        {
            "manifest": checksum(root / "manifest.json"),
            "episodes": done,
            "videos": reviewed,
            "pairs": pairs,
            "comparisons": films,
            "errors": errors,
            "post_errors": post_errors,
        },
    )
    if errors or post_errors or len(films) != len(rows):
        state("completed_with_errors")
        raise RuntimeError("review errors in status.json, no trial retries")
    state("complete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--ports", nargs="+", required=True, type=int)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--astra-workers", type=int, default=8)
    p.add_argument("--render-workers", type=int, default=8)
    args = p.parse_args()
    root = (STORE / args.name).resolve()
    if (
        root.parent != STORE.resolve()
        or len(args.ports) != len(set(args.ports))
        or min(args.astra_workers, args.render_workers) < 1
    ):
        p.error("use a fresh experiment name, distinct ports and positive worker counts")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, root)


if __name__ == "__main__":
    main()
