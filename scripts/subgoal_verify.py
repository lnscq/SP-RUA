"""Recreate the frozen opening from cached replies, verify later requests, and replay the evaluator."""

import argparse
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from s2b.agent import save
from s2b.experience.resets import register
from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from scripts.experience_audit import plan_again, verify_camera
from scripts.experience_verify import check_trace
from scripts.subgoal_audit import LOCK, STORE


def check_later(path):
    item = read(path / "context.json")
    req = read(path / "request.json")
    camera = "camera.png" if "state" in item else "image.png"
    cli = req.get("model") == "codex-cli"
    params = (
        {"model": "codex-cli"}
        if cli
        else {"model": "local-vlm", "seed": 23, "max_tokens": 1500, "temperature": 0}
    )
    if (
        req
        != {
            **params,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": item["schema"]},
            },
            "system": item["prompt"],
            "observation": item.get("state", item.get("input")),
            "image": camera,
        }
        or checksum(path / camera) != item["image_sha256"]
    ):
        raise ValueError(f"context differs from request {path}")
    raw = (path / "raw.txt").read_text()
    response = read(path / "response.json")
    if cli and (response["image_sha256"] != item["image_sha256"] or response["interface"] != "codex exec"):
        raise ValueError("wrong CLI response")
    if raw != (response["answer"] if cli else response["choices"][0]["message"]["content"]):
        raise ValueError(f"reply differs {path}")


def opening(run, dest):
    # Supply only the camera stream and recorded opening answers to the original planner.
    (dest / "input").mkdir()
    for name in ("calibration.json", "observation.json", "rgb_0000.png", "rgb_0056.png", "rgb_0129.png"):
        shutil.copyfile(run / "input" / name, dest / "input" / name)
    later = 0
    for file in (run / "plan").rglob("request.json"):
        rel = file.parent.relative_to(run / "plan")
        if rel.parts[0] == "agent":
            check_later(file.parent)
            later += 1
            continue
        target = dest / "logged" / rel
        target.mkdir(parents=True, exist_ok=True)
        for name in ("request.json", "response.json", "image.png", "raw.txt"):
            shutil.copyfile(file.parent / name, target / name)
    count = plan_again(dest, read(LOCK / "relative.json"), LOCK / "bank")
    for name in ("decision.json", "baseline/intent.json", "semantic/semantic.json"):
        saved = run / "plan" / name
        new = dest / "plan" / name
        if saved.exists() != new.exists() or (saved.exists() and read(saved) != read(new)):
            raise ValueError(f"opening mismatch in {run} at {name}")
    return count, later


def verify(run):
    register()
    scan = verify_camera(run)
    with tempfile.TemporaryDirectory(dir=STORE) as scratch:
        original, later = opening(run, Path(scratch))
    score = check_trace(run)
    proof = {
        "record": checksum(run / "complete.json"),
        "opening_replayed": True,
        "opening_calls": original,
        "later_calls": later,
        "views": scan,
        "scoring": score,
    }
    save(run / "verify.json", proof)
    print(run.relative_to(STORE), original, later, score["matched"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    runs = sorted({item.parent for pat in args.patterns for item in STORE.glob(pat + "/complete.json")})
    if not runs:
        parser.error("no completed runs")
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(verify, runs))
    print(f"verified {len(runs)} runs")
