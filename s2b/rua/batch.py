"""Freeze a single Base Pass@1 policy, then run every initial scene once without scoring."""

import argparse
import fcntl
import json
import platform
import shutil
import time
import traceback
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import onnxruntime
import scipy

from s2b.agent import save
from s2b.locoman.freeze import checksum, controller_files
from s2b.locoman.scene import DATA, LOC, TASKS, WARMUP
from s2b.model import DT, ROOT
from s2b.onboard.memory import validate
from s2b.onboard.reflect import read
from scripts.prepare_rua import REV

from . import backend, episode

DEFAULT = Path("results/rua/pass1")
GIT_REV = "6eb3f666992978ed4158fe49e01f87dd30ae298c"
MODELS = ("Qwen3VL-8B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf")


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    tmp = path.with_suffix(".part")
    save(tmp, value)
    tmp.replace(path)


def sources():
    paths = [
        ROOT / "s2b/rua" / (name + ".py")
        for name in ("backend", "episode", "retarget", "client", "batch", "rehearse", "demonstrations")
    ]
    paths.extend([ROOT / "s2b/locoman/episode.py", ROOT / "scripts/prepare_rua.py"])
    paths.extend(sorted((LOC / "eval").rglob("*.py")))
    paths.extend(sorted(DATA.glob("*.json")))
    return {**controller_files(), **{str(p.relative_to(ROOT)): checksum(p) for p in paths}}


def assets(root):
    return {
        str(p.relative_to(root)): checksum(p)
        for p in [root / "relative.json", root / "schedule.json", *sorted((root / "bank").glob("*"))]
    }


def versions():
    return dict(
        mujoco=mj.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        cv2=cv2.__version__,
        onnxruntime=onnxruntime.__version__,
    )


def freeze(root, training, relative, preflight, model_dir):
    if (root / "manifest.json").exists() or (root / "episodes").exists():
        raise FileExistsError("freeze exactly once before control")
    keys = backend.cases()
    ready = read(preflight)
    if not all(r["ok"] and r["hz"] == 2000 for r in ready):
        raise ValueError("incomplete scene preflight")
    checked = {(r["task"], r["scene"]): r["xml_sha256"] for r in ready}
    schedule = []
    skills = read(training / "bank/bank.json")["skills"]
    covered = {x["instruction"] for x in skills}
    if len(keys) != 720 or len(set(keys)) != 720:
        raise ValueError("incomplete or duplicate Base list")
    for i, (key, code) in enumerate(keys):
        spec = backend.setup(key, code)["locoman"]
        if spec["xml_sha256"] != checked[key, code] or spec["instruction"] not in covered:
            raise ValueError("unverified asset or missing demonstration")
        schedule.append(dict(id=i, **spec, development_overlap=key in TASKS.values() and code == "scene_10"))
    if sum(r["development_overlap"] for r in schedule) != 5:
        raise ValueError("missing development cases")
    root.mkdir(exist_ok=True, parents=True)
    atomic(root / "schedule.json", schedule)
    atomic(root / "relative.json", validate(read(relative)))
    shutil.copytree(training / "bank", root / "bank", dirs_exist_ok=True)
    plan = dict(
        created=utc(),
        name="LocoMan-Base G1 + O6 local Pass@1",
        code=GIT_REV,
        dataset=REV,
        task_count=36,
        scene_count=20,
        attempts=1,
        warmup_ticks=WARMUP,
        control_dt_s=DT,
        timing="2x timeouts from dataset_timeouts, scan included, simulation clock",
        scoring="after control seal, all scenes including failures and five development overlaps",
        observations=["instruction", "left RGB", "camera calibration", "robot encoders", "IMU"],
        examples=len(skills),
        training_attempts=len(read(training / "history.json")),
        provenance_sha256=checksum(training / "provenance.json"),
        preflight_sha256=checksum(preflight),
        model={p: checksum(model_dir / p) for p in MODELS},
        versions=versions(),
        sources=sources(),
        assets=assets(root),
    )
    atomic(root / "manifest.json", plan)
    print("Frozen", checksum(root / "manifest.json"), len(schedule), "scenes", flush=True)


def locked(root):
    meta = read(root / "manifest.json")
    if versions() != meta["versions"] or sources() != meta["sources"] or assets(root) != meta["assets"]:
        raise ValueError("version, policy, evaluator or skill bank changed")
    schedule = read(root / "schedule.json")
    if [(r["task"], r["scene"]) for r in schedule] != backend.cases():
        raise ValueError("scene order mismatch")
    return schedule


def folder(root, r):
    return root / "episodes" / f"{r['id']:04d}"


def verify_case(root, r, deep=True):
    dst = folder(root, r)
    log = read(dst / "complete.json")
    spec = read(dst / "environment.json")["locoman"]
    if log["training"] or log["warmup"] != WARMUP or log["duration"] != r["seconds"]:
        raise ValueError("incorrect timing or split")
    if spec != {k: v for k, v in r.items() if k not in ("id", "development_overlap")}:
        raise ValueError("different task or scene")
    if deep:
        for name, expected in log["hashes"].items():
            if checksum(dst / name) != expected:
                raise ValueError(f"changed {dst / name}")
    return checksum(dst / "complete.json")


def one(root, r, port):
    dst = folder(root, r)
    if (dst / "complete.json").is_file():
        return verify_case(root, r)
    if dst.exists():
        raise FileExistsError(f"interrupted trial requires inspection: {dst}")
    spec = backend.setup(r["task"], r["scene"])
    if any(spec["locoman"][k] != r[k] for k in spec["locoman"]):
        raise ValueError("configuration changed")
    episode.run(spec, dst, validate(read(root / "relative.json")), root / "bank", port)
    return verify_case(root, r)


def sealed(root):
    meta = read(root / "sealed.json")
    if meta["manifest"] != checksum(root / "manifest.json") or len(meta["episodes"]) != 720:
        raise ValueError("incomplete trial seal")
    return meta["episodes"]


def control(root, workers, ports, model_dir):
    if (root / "sealed.json").is_file():
        sealed(root)
        print("Already sealed. No control executed.")
        return
    schedule = locked(root)
    for p, sha in read(root / "manifest.json")["model"].items():
        if checksum(model_dir / p) != sha:
            raise ValueError("changed multimodal model")
    for port in ports:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as response:
            if json.load(response)["status"] != "ok":
                raise RuntimeError("VLM unavailable")
    start = time.monotonic()
    traces = {}
    errors = {}
    begun = utc()

    def status():
        atomic(
            root / "status.json",
            dict(
                started=begun,
                updated=utc(),
                seconds=round(time.monotonic() - start, 2),
                workers=workers,
                planned=len(schedule),
                completed=len(traces),
                errors=errors,
            ),
        )

    status()
    print("Control started", begun, workers, "workers", ports, flush=True)
    with ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(one, root, r, ports[r["id"] % len(ports)]): r["id"] for r in schedule}
        for future in as_completed(pending):
            i = pending[future]
            try:
                traces[str(i)] = future.result()
            except Exception:
                errors[str(i)] = traceback.format_exc()
                print("ERROR", i, errors[str(i)][-800:], flush=True)
            status()
            print(
                len(traces),
                "/",
                len(schedule),
                "id",
                i,
                "errors",
                len(errors),
                "wall_s",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    if errors or len(traces) != len(schedule):
        raise RuntimeError("unsealed batch, see status.json")
    locked(root)
    atomic(
        root / "sealed.json",
        dict(
            created=utc(),
            manifest=checksum(root / "manifest.json"),
            episodes={str(i): traces[str(i)] for i in range(len(schedule))},
        ),
    )
    print("Sealed", checksum(root / "sealed.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "control", "both"))
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--training", type=Path, default=Path("results/rua/training"))
    parser.add_argument("--relative", type=Path, default=Path("results/onboard/freeze/frozen.json"))
    parser.add_argument("--preflight", type=Path, default=Path("results/rua/preflight_final.json"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--ports", type=int, nargs="+", default=[18700])
    parser.add_argument("--workers", type=int, default=16)
    a = parser.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    with (a.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.stage != "control":
            freeze(a.root, a.training, a.relative, a.preflight, a.model_dir)
        if a.stage != "freeze":
            control(a.root, a.workers, a.ports, a.model_dir)


if __name__ == "__main__":
    main()
