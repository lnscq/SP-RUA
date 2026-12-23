"""Verify sealed episodes and render annotated playback without any new policy calls."""

import argparse
import fcntl
import multiprocessing as mp
import os
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch


def progress(steps, elapsed):
    done = sum(s["completed"] and s["elapsed"] <= elapsed + 1e-9 for s in steps)
    label = "全部完成" if done == len(steps) else "待完成  " + steps[done]["name"]
    return f"判分回放   {done}/{len(steps)}   ·   {label}"


def init():
    slot = (mp.current_process()._identity or (1,))[0]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str((slot - 1) % 8)
    from scripts import continuation_review

    continuation_review.setup()


def render(folder, result):
    from PIL import ImageDraw

    from s2b.onboard.reflect import read
    from scripts import subgoal_render as film
    from scripts.render import PALE, text

    # Adapt the existing comparison film's labels only in this offline worker.
    long = result["task"].startswith("Long-Horizon-Execution/")
    original = film.generate
    scan = read(folder / "complete.json")["scan"]
    log = film.read_trace(folder)
    if log and log[0]["tick"] == 0:
        log[0] = {**log[0], "tick": scan - 1}

    def caption(draw, x, y, value, *args):
        if long and (x, y) == (26, 674):
            return
        value = value.replace("LocoMan 子集", "LocoMan 全量").replace("每项 10 场", "每项 20 场")
        text(draw, x, y, value, *args)

    def generate(src):
        for i, image in enumerate(original(src)):
            if long:
                # End-of-episode ticks sometimes fall between sampled frames.
                tick = i * 4
                if tick + 4 >= result["control_steps"]:
                    tick = result["control_steps"]
                label = progress(result["criteria"]["step_results"], tick * result["control_dt"])
                text(ImageDraw.Draw(image), 26, 674, label, 17, PALE)
            yield image

    with (
        patch.object(film, "text", caption),
        patch.object(film, "generate", generate),
        patch.object(film, "read_trace", lambda _: log),
    ):
        film.render(folder)


def decode(path, steps):
    from scripts.replan_report import check_film

    check_film(path, steps)
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        stderr=subprocess.STDOUT,
    )
    if int(result) != (steps + 3) // 4:
        raise ValueError(f"video decode incomplete {path}")
    return int(result)


def review(row):
    from s2b.locoman.freeze import checksum
    from s2b.onboard.reflect import read
    from scripts import run_continuation
    from scripts.continuation_review import commands
    from scripts.continuation_rua import MODE, RUN, batch, condition, rua
    from scripts.duel_policy import audit
    from scripts.experience_audit import verify_camera
    from scripts.experience_verify import check_trace

    dst = batch.folder(RUN, row)
    digest = rua.verify(RUN, row)
    if read(dst / "condition.json") != condition(RUN):
        raise ValueError("unexpected controller, reset or model")
    result = read(dst / "result.json")
    calls = audit(dst, "qwen")
    views = verify_camera(dst)
    proof = check_trace(dst)
    with patch.object(run_continuation, "LOCK", RUN):
        control = commands(dst, MODE)
    if len(calls) != control["requests"] or control["steps"] != result["control_steps"]:
        raise ValueError("request or control count differs")
    render(dst, result)
    film = dst / "review.mp4"
    record = {
        "record": digest,
        "views": views,
        "score": proof,
        "control": control,
        "calls": sorted(calls),
        "frames_decoded": decode(film, control["steps"]),
        "video": checksum(film),
        "bytes": film.stat().st_size,
        "review_code": checksum(Path(__file__)),
    }
    batch.atomic(dst / "verify.json", record)
    return record


def validate_record(dst, seal):
    from s2b.locoman.freeze import checksum
    from s2b.onboard.reflect import read

    r = read(dst / "verify.json")
    proof, control = r["score"], r["control"]
    n = read(dst / "result.json")["control_steps"]
    film = dst / "review.mp4"
    if not (
        r["record"] == checksum(dst / "complete.json") == seal
        and proof["matched"]
        and proof["episode"] == dst.name
        and proof["source"] == checksum(dst / "result.json")
        and proof["states"] == n + 1
        and control["identical"]
        and control["steps"] == n
        and control["requests"] == len(r["calls"])
        and r["frames_decoded"] == (n + 3) // 4
        and r["bytes"] == film.stat().st_size
        and r["video"] == checksum(film)
    ):
        raise ValueError(f"inconsistent verification record {dst}")
    return r


def finalize(rows):
    from s2b.locoman.freeze import checksum
    from scripts.continuation_rua import RUN, batch

    seals = batch.sealed(RUN)
    checked = {str(r["id"]): validate_record(batch.folder(RUN, r), seals[str(r["id"])]) for r in rows}
    if len(checked) != len(seals):
        raise ValueError("incomplete verification")
    totals = {
        "episodes": len(checked),
        "frames": sum(r["frames_decoded"] for r in checked.values()),
        "video_bytes": sum(r["bytes"] for r in checked.values()),
        "ticks": sum(r["control"]["steps"] for r in checked.values()),
        "requests": sum(r["control"]["requests"] for r in checked.values()),
        "states": sum(r["score"]["states"] for r in checked.values()),
        "seal": checksum(RUN / "sealed.json"),
        "summary": checksum(RUN / "summary.json"),
    }
    batch.atomic(RUN / "reviews.json", {**totals, "checked": checked})
    print(totals, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--final", action="store_true")
    a = parser.parse_args()
    from s2b.onboard.reflect import read
    from scripts.continuation_rua import RUN, batch, rua, sources

    with (RUN / ".review.lock").open("a") as lock, patch.object(rua, "sources", sources):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = rua.locked(RUN)
        if a.final:
            batch.sealed(RUN)
            if a.ids or not (RUN / "summary.json").is_file():
                raise ValueError("final review requires the entire sealed batch")
        ready = []
        for r in rows:
            if a.ids and r["id"] not in a.ids:
                continue
            dst = batch.folder(RUN, r)
            if (dst / "complete.json").is_file() and not (dst / "verify.json").exists():
                ready.append(r)
        print("Checking", len(ready), "completed recordings", batch.utc(), flush=True)
        errors = {}
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=init) as pool:
            jobs = {pool.submit(review, row): row["id"] for row in ready}
            for i, job in enumerate(as_completed(jobs), 1):
                try:
                    job.result()
                    print("VERIFIED", i, len(ready), jobs[job], flush=True)
                except Exception:  # noqa: BLE001 - preserve every failed recording's traceback.
                    errors[jobs[job]] = traceback.format_exc()
                    print("ERROR", jobs[job], errors[jobs[job]], flush=True)
        if errors:
            raise RuntimeError(f"review failed for {sorted(errors)}")
        if a.final:
            if read(RUN / "status.json")["errors"]:
                raise ValueError("unexpected infrastructure errors")
            finalize(rows)


if __name__ == "__main__":
    main()
