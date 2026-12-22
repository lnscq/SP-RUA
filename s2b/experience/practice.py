"""Practice-only hardware interface. Only poses, encoders, requests and onboard RGB are feedback."""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.locoman.device import SimDevice
from s2b.locoman.observe import start
from s2b.model import DT
from s2b.onboard.reflect import read
from s2b.rua.backend import Camera
from s2b.rua.episode import scan_cmd
from s2b.sim import Command

from .resets import ids, reset_world, setup


def parallel(fn, jobs, workers, **kwargs):
    jobs = list(jobs)
    now = time.monotonic()
    out = [None] * len(jobs)
    with ProcessPoolExecutor(workers, **kwargs) as pool:
        tasks = {pool.submit(fn, *row): j for j, row in enumerate(jobs)}
        for done, item in enumerate(as_completed(tasks), 1):
            j = tasks[item]
            try:
                out[j] = item.result()
            except Exception:
                print("error", str(jobs[j])[:200], flush=True)
                raise
            if done % 10 == 0 or done == len(jobs) or done == 1:
                print(done, len(jobs), round(time.monotonic() - now, 1), str(out[j])[:140], flush=True)
    return out


@lru_cache(1)
def equipment(i, perturb):
    if i not in ids("train") + ids("dev"):
        raise ValueError("practice restricted to train and development")
    spec = setup(i, perturb)
    return reset_world(spec), spec


def load_signal(folder):
    with np.load(folder / "feedback.npz", allow_pickle=False) as data:
        return {name: data[name] for name in ("poses", "reference", "fingers", "requests")}


def packet(folder, cmd):
    np.savez_compressed(folder / "program.npz", ref=cmd.ref, fingers=cmd.fingers, hold=cmd.hold)
    save(folder / "clock.json", cmd.phases)


def load_command(folder):
    with np.load(folder / "program.npz", allow_pickle=False) as d:
        cmd = Command(d["ref"], d["fingers"], d["hold"], read(folder / "clock.json"))
    cmd.check(12)
    return cmd


def execute(i, cmd, folder, *, perturb=None, looks=None, policy=None, ticks=None):
    """One reset, warmup, side scan, then playback. The optional reflex sees only onboard signals."""
    if (folder / "experience.json").exists():
        raise FileExistsError("do not replace experience")
    cmd.check(12)
    w, spec = equipment(i, tuple(perturb) if perturb is not None else None)
    device = SimDevice(w)
    ctrl = start(device)
    lens = device.lens()
    scan, _ = scan_cmd()
    archive = []
    for k in range(len(scan.ref) - 1):
        archive.append(device.d.qpos.copy())
        device.advance(ctrl.act(scan, k))
        ctrl.odom.update(device.sample())
    nscan = len(archive)
    folder.mkdir(parents=True, exist_ok=True)
    packet(folder, cmd)
    poses = []
    fingers = []
    requests = []
    refs = []
    cameras = []
    horizon = ticks if ticks else len(cmd.ref) - 1
    camera = Camera(w) if looks else None
    if looks:
        save(
            folder / "calibration.json",
            dict(K=lens.K.tolist(), mount=lens.mount.tolist(), quat=lens.quat.tolist()),
        )
    try:
        for k in range(horizon):
            j = min(k, len(cmd.ref) - 1)
            archive.append(device.d.qpos.copy())
            q = device.finger_encoders()
            poses.append(ctrl.odom.poses.copy())
            fingers.append(q)
            photo = None
            if looks and k in looks:
                photo = device.rgb(camera)
                origin, axes = ctrl.odom.camera(lens)
                name = f"rgb_{k:04d}.png"
                Image.fromarray(photo).save(folder / name)
                cameras.append(dict(k=k, origin=origin.tolist(), axes=axes.tolist(), image=name))
            if policy is not None:
                policy(cmd, j, ctrl.odom, q, photo, lens)
            refs.append(cmd.ref[j].copy())
            requests.append(cmd.fingers[j].copy())
            device.advance(ctrl.act(cmd, j))
            ctrl.odom.update(device.sample())
    finally:
        if camera is not None:
            camera.r.close()
    if abs(device.d.time - (nscan + horizon + 20) * DT) > 1e-6 or any(r.number for r in device.d.warning):
        raise FloatingPointError("invalid integration")
    archive.append(device.d.qpos.copy())
    feedback = dict(
        poses=np.stack(poses),
        reference=np.stack(refs),
        fingers=np.stack(fingers),
        requests=np.stack(requests),
    )
    if not all(np.isfinite(rows).all() for rows in [*feedback.values(), archive]):
        raise FloatingPointError("nonfinite rollout")
    np.savez_compressed(folder / "feedback.npz", **feedback)
    np.savez_compressed(folder / "archive.npz", qpos=np.stack(archive))
    save(folder / "environment.json", spec)
    save(folder / "views.json", cameras)
    return feedback
