"""Replay RUA decisions and motor commands without the world, checker or another model call."""

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np

from s2b.locoman.freeze import checksum
from s2b.model import DT
from s2b.onboard.body import Lens, Odometry, Sample, robot
from s2b.onboard.reflect import read
from s2b.rua import batch, client, episode


def verify_camera(base):
    packet = read(base / "input/observation.json")
    if set(packet) != {"intrinsic", "instruction", "frames"}:
        raise ValueError("unknown packet field")
    rig = read(base / "input/calibration.json")
    if set(rig) != {"K", "mount", "quat"} or packet["intrinsic"] != rig["K"]:
        raise ValueError("invalid rig")
    lens = Lens(*(np.array(rig[k]) for k in ("K", "mount", "quat")))
    sense = Odometry(robot())
    times = {round(x["t"] / DT): x for x in packet["frames"]}
    if list(times) != list(episode.scan_cmd()[1]):
        raise ValueError("different capture schedule")
    with np.load(base / "local.npz", allow_pickle=False) as data:
        if set(data.files) != {"joint", "rate", "gyro", "delta", "warmup", "body", "hands"}:
            raise ValueError("unexpected sensor channel")
        start = int(data["warmup"])
        sensors = {k: data[k] for k in ("joint", "rate", "gyro", "delta")}
        n = len(data["body"])
        if len(data["hands"]) != n or any(len(sensors[k]) != n + start + (k != "delta") for k in sensors):
            raise ValueError("truncated local replay")
    for j in range(start + max(times) + 1):
        sample = Sample(
            sensors["joint"][j],
            sensors["rate"][j],
            sensors["gyro"][j],
            sensors["delta"][j - 1] if j else np.empty((0, 3)),
        )
        sense.update(sample)
        if j - start in times:
            frame = times[j - start]
            if set(frame) != {"image", "t", "origin", "axes"} or frame["image"] != f"rgb_{j - start:04d}.png":
                raise ValueError("invalid camera record")
            origin, axes = sense.camera(lens)
            np.testing.assert_array_equal(frame["origin"], origin)
            np.testing.assert_array_equal(frame["axes"], axes)
    return len(times)


def replay_inputs(src, base):
    (base / "input").mkdir()
    for p in (src / "input").iterdir():
        if p.name in ("observation.json", "calibration.json") or (
            p.suffix == ".png" and p.name.startswith(("rgb_", "check_"))
        ):
            shutil.copyfile(p, base / "input" / p.name)
    for name in ("local.npz", "gaze.json"):
        shutil.copyfile(src / name, base / name)
    for file in (src / "plan").rglob("request.json"):
        rel = file.parent.relative_to(src / "plan")
        out = base / "logged" / rel
        out.mkdir(parents=True, exist_ok=True)
        for name in ("request.json", "response.json", "raw.txt", "image.png"):
            shutil.copyfile(file.parent / name, out / name)


def plan_again(base, memory, bank):
    target = base / "plan"
    used = set()

    def recorded(prompt, observation, image_path, folder, seed=23, *, schema=None):
        rel = folder.relative_to(target)
        source = base / "logged" / rel
        if rel in used or not source.exists():
            raise RuntimeError("VLM request path differs")
        used.add(rel)
        if checksum(image_path) != checksum(source / "image.png"):
            raise RuntimeError("unexpected VLM image")
        fmt = (
            dict(type="json_object")
            if schema is None
            else dict(type="json_schema", json_schema=dict(name="answer", strict=True, schema=schema))
        )
        expected = dict(
            model="local-vlm",
            seed=seed,
            max_tokens=1500,
            temperature=0,
            response_format=fmt,
            system=prompt,
            observation=observation,
            image=image_path.name,
        )
        if read(source / "request.json") != expected:
            raise RuntimeError("unexpected VLM prompt")
        raw = (source / "raw.txt").read_text()
        if raw != read(source / "response.json")["choices"][0]["message"]["content"]:
            raise RuntimeError("substituted model answer")
        return json.loads(raw)

    with patch("s2b.rua.client.ask", recorded), patch("s2b.onboard.intent.ask", recorded):
        client.plan(base / "input", target, memory, bank)
    if len(used) != len(list((base / "logged").rglob("request.json"))):
        raise ValueError("request count mismatch")
    return len(used)


def prove(src, bank, relative):
    with tempfile.TemporaryDirectory() as temp:
        dst = Path(temp)
        replay_inputs(src, dst)
        scan = verify_camera(dst)
        asks = plan_again(dst, read(relative), bank)
        if read(dst / "plan/decision.json") != read(src / "plan/decision.json"):
            raise ValueError(f"inconsistent plan at {src}")
        proof = episode.certify(dst, bank)
    return dict(episode=src.name, requests=asks, scan_frames=scan, **proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=batch.DEFAULT)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--pilots", action="store_true")
    args = p.parse_args()
    root = args.root
    bank = root / "bank"
    if args.pilots:
        # The four training-only smoke runs preceded the last feedback stage.
        # Restore that snapshot deterministically rather than replaying them
        # with the different wrist references chosen for the evaluation.
        from s2b.rua.rehearse import export

        pre = root.parent / "pre_iteration"
        pre.mkdir(exist_ok=True)
        history = read(root.parent / "training/history.json")
        export(pre, [r for r in history if r["trial"] < 4])
        bank = pre / "bank"
        items = sorted((root.parent / "pilot").glob("*/complete.json"))
        paths = [p.parent for p in items]
        output = root.parent / "pilot_replay.json"
    else:
        checks = batch.sealed(root)
        schedule = batch.locked(root)
        paths = [batch.folder(root, row) for row in schedule]
        for r, path in zip(schedule, paths, strict=True):
            if checksum(path / "complete.json") != checks[str(r["id"])]:
                raise ValueError("unsealed episode")
        output = root / "audit.json"
    if not paths:
        raise ValueError("no cases")
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        pending = {pool.submit(prove, path, bank, root / "relative.json"): path for path in paths}
        for i, f in enumerate(as_completed(pending), 1):
            try:
                records.append(f.result())
            except Exception as exc:
                raise RuntimeError(f"mismatch at {pending[f]}") from exc
            if i % 20 == 0:
                print(i, len(paths), "matched", flush=True)
    total = {key: sum(r[key] for r in records) for key in ("requests", "scan_frames", "ticks", "looks")}
    total.update(exact=all(r["exact"] for r in records), episodes=len(records), cached_model_responses=True)
    batch.atomic(output, dict(**total, results=sorted(records, key=lambda r: r["episode"])))
    print(total, flush=True)


if __name__ == "__main__":
    main()
