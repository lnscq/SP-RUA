"""Practice sparse retargeting on training recordings, without any task checker."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from s2b.agent import save
from s2b.locoman.device import SimDevice
from s2b.locoman.observe import start
from s2b.model import DT, ROOT
from s2b.onboard.body import sweep
from s2b.onboard.reflect import read

from . import backend
from .retarget import build, descriptor, extract

HUMAN = ROOT / "data/rua/human"


def objective(actual, reference, encoders, requests):
    """Continuous tracking, balance and actuator response, all in local coordinates."""
    diff = np.linalg.norm(actual[:, :, :3] - reference[:, :, :3], axis=2)
    palms = diff[:, 2:4]
    ankle = diff[:, 4:]
    gap = float(np.percentile(palms, 75))
    foot = float(np.percentile(ankle, 75))
    center = float(np.percentile(diff[:, 0], 90))
    z = actual[:, 0, 2]
    minimum = float(np.percentile(z, 2))
    stable = float(np.clip((minimum - 0.2) / 0.25, 0, 1))
    # Persistent asymmetric deviations imply a possible object between the fingers.
    load = []
    for a in (2, 8):
        bend = slice(a, a + 4)
        active = requests[:, bend].mean(1) > 0.40
        response = (requests[:, bend] - encoders[:, bend]).std(1)
        load.append(float(np.sum(active & (response > 0.0025)) * DT))
    grip = min(1.0, max(load) / 0.65)
    fit = 0.52 * np.exp(-gap / 0.13) + 0.20 * np.exp(-foot / 0.07) + 0.28 * np.exp(-center / 0.15)
    return dict(
        confidence=float(stable * (0.94 * fit + 0.06 * grip)),
        balance=stable,
        palm_p75=gap,
        ankle_p75=foot,
        pelvis_p90=center,
        possible_load_seconds=load,
    )


def compensate(cmd, correction):
    if correction is None:
        return cmd
    with np.load(correction / "feedback.npz", allow_pickle=False) as log:
        prior = log["reference"]
        measured = log["poses"]
    if prior.shape != cmd.ref[:-1].shape or not np.allclose(prior, cmd.ref[:-1], atol=1e-8):
        raise ValueError("the reference changed before iterative learning")
    # Filter short impacts, compensate latency and saturate the next wrist change.
    delta = prior[:, 2:4, :3] - measured[:, 2:4, :3]
    delta = gaussian_filter1d(delta, sigma=5, axis=0, mode="nearest")
    n = len(cmd.ref)
    lead = np.minimum(np.arange(n) + 3, n - 2)
    delta = delta[lead]
    length = np.linalg.norm(delta, axis=2, keepdims=True)
    gain = np.minimum(0.58, 0.055 / np.maximum(0.001, length))
    gain *= np.clip(1.7 - 3 * length, 0.0, 1.0)
    gain *= np.clip(np.arange(n) / 42.0, 0, 1)[:, None, None]
    cmd.ref[:, 2:4, :3] += gain * delta
    return cmd


def exercise(item):
    trial, example, params, dst, *prior = item
    if (dst / "experience.json").exists():
        saved = read(dst / "experience.json")
        if saved["episode"] != example or saved["params"] != params:
            raise ValueError("different exercise")
        return saved
    stem = HUMAN / f"{example:06d}"
    record = read(stem.with_suffix(".json"))
    # Only simulator setup needs the data namespace.
    task = "/".join(Path(record["source"]).parts[2:4])
    spec = backend.setup(task, f"demo_{example:06d}")
    w = backend.world(spec)
    clip = extract(stem.with_suffix(".npz"))
    command = compensate(build(*clip, **params), prior[0] if prior else None)
    device = SimDevice(w)
    ctrl = start(device)
    scan, _ = sweep()
    poses = []
    reference = []
    enc = []
    requests = []
    archive = []
    for plan in [scan, command]:
        for i in range(len(plan.ref) - 1):
            archive.append(device.d.qpos.copy())
            if plan is command:
                poses.append(ctrl.odom.poses.copy())
                reference.append(plan.ref[i])
                enc.append(device.finger_encoders())
                requests.append(plan.fingers[i])
            action = ctrl.act(plan, i)
            device.advance(action)
            ctrl.odom.update(device.sample())
        if not np.isfinite(ctrl.odom.poses).all():
            raise ValueError("nonfinite feedback")
    archive.append(device.d.qpos.copy())
    poses, reference, enc, requests = map(np.stack, (poses, reference, enc, requests))
    evidence = objective(poses, reference, enc, requests)
    dst.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dst / "feedback.npz", poses=poses, reference=reference, fingers=enc, requests=requests
    )
    np.savez_compressed(dst / "archive.npz", qpos=np.stack(archive))
    save(dst / "environment.json", spec)
    data = dict(episode=example, trial=trial, params=params, **evidence)
    if prior:
        data["prior"] = str(prior[0].relative_to(dst.parents[1]))
    save(dst / "experience.json", data)
    return data


def candidates(base, ids):
    return [(0, i, {}, base / f"raw/{i:06d}") for i in ids]


def refinement(base, records, count=3):
    groups = {}
    for r in records:
        key = read(HUMAN / f"{r['episode']:06d}.json")["instruction"]
        groups.setdefault(key, []).append(r)
    rng = np.random.default_rng(6237)
    todo = []
    for key, samples in sorted(groups.items()):
        ranked = sorted(samples, key=lambda x: -x["confidence"])
        for j in range(count):
            e = ranked[j % 2]["episode"]
            values = rng.uniform(-1.0, 1.0, 5)
            params = dict(
                zip(
                    ("tempo", "reach", "grip", "drop", "lateral"),
                    ([1.0, 0.0, 1.0, 0.0, 0.0] + values * [0.17, 0.035, 0.24, 0.03, 0.028]).round(6).tolist(),
                )
            )
            todo.append((j + 1, e, params, base / f"probe/{e:06d}_{j + 1}"))
    return todo


def practice(queue, workers):
    results = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(exercise, x): x for x in queue}
        for count, f in enumerate(as_completed(futures), 1):
            try:
                r = f.result()
            except Exception as exc:
                print("exercise failed", futures[f][1], type(exc).__name__, str(exc)[:170], flush=True)
                continue
            results.append(r)
            print(count, len(queue), r["episode"], r["trial"], round(r["confidence"], 4), flush=True)
    if len(results) != len(queue):
        raise RuntimeError("missing practice records")
    return sorted(results, key=lambda v: (v["episode"], v["trial"]))


def corrections(base, records):
    chosen = {}
    for r in records:
        i = r["episode"]
        if i not in chosen or r["confidence"] > chosen[i]["confidence"]:
            chosen[i] = r
    jobs = []
    for i, r in sorted(chosen.items()):
        source = base / "raw" / f"{i:06d}" if not r["trial"] else base / "probe" / f"{i:06d}_{r['trial']}"
        jobs.append((4, i, r["params"], base / "iterate" / f"{i:06d}", source))
    return jobs


def export(base, records):
    # No recording IDs, hardware root offsets, source asset names or object labels are supplied
    # to inference. The only retrieval keys are language and a small RGB descriptor.
    chosen = {}
    for r in records:
        i = r["episode"]
        if i not in chosen or r["confidence"] > chosen[i]["confidence"]:
            chosen[i] = r
    rows = []
    thumbnails = []
    output = base / "bank"
    output.mkdir(exist_ok=True)
    for i, r in sorted(chosen.items()):
        stem = HUMAN / f"{i:06d}"
        text = read(stem.with_suffix(".json"))["instruction"]
        cmd = build(*extract(stem.with_suffix(".npz")), **r["params"])
        if "prior" in r:
            cmd = compensate(cmd, base / r["prior"])
        np.savez_compressed(output / f"{len(rows):04d}.npz", ref=cmd.ref, fingers=cmd.fingers)
        rgb = np.array(Image.open(stem.with_suffix(".png")).convert("RGB"))
        thumbnails.append(descriptor(rgb))
        from shutil import copyfile

        copyfile(ROOT / "data/rua/demo_views" / f"{i:06d}.npz", output / f"{len(rows):04d}.views.npz")
        rows.append(
            dict(
                instruction=text,
                confidence=r["confidence"],
                parameters=r["params"],
                lead=round(cmd.phases["prepare"][1] / DT),
            )
        )
    np.save(output / "descriptors.npy", np.stack(thumbnails))
    save(output / "bank.json", dict(skills=rows))
    save(base / "history.json", records)
    save(base / "provenance.json", list(chosen.values()))
    print("bank", len(rows), "attempts", len(records), flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--workers", type=int, default=18)
    a.add_argument("--probes", type=int, default=3)
    opt = a.parse_args()
    ids = read(HUMAN / "index.json")["selected"]
    first = practice(candidates(opt.root, ids), opt.workers)
    more = practice(refinement(opt.root, first, opt.probes), opt.workers) if opt.probes else []
    iteration = practice(corrections(opt.root, first + more), opt.workers)
    export(opt.root, first + more + iteration)


if __name__ == "__main__":
    main()
