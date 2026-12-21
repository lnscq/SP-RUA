"""One uninterrupted G1 trial. No checker output, world poses or object IDs go to the client."""

import os
import time
from functools import lru_cache

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.locoman.device import SimDevice
from s2b.locoman.freeze import checksum
from s2b.locoman.observe import start
from s2b.model import DT
from s2b.onboard.body import sweep
from s2b.onboard.reflect import read

from . import backend, client


@lru_cache(1)
def scan_cmd():
    return sweep()


def spin(device, controller, cmd, k, samples):
    action = controller.act(cmd, k)
    device.advance(action)
    sample = device.sample()
    samples.append(sample)
    controller.odom.update(sample)
    return action


def acquire(device, camera, controller, scan, ids, lens, caption, folder, samples, archive, outputs):
    folder.mkdir(exist_ok=True, parents=True)
    frames = []
    for k in range(len(scan.ref) - 1):
        archive.append((device.d.qpos.copy(), device.d.qvel.copy()))
        if k in ids:
            pos, axes = controller.odom.camera(lens)
            name = f"rgb_{k:04d}.png"
            Image.fromarray(device.rgb(camera)).save(folder / name)
            frames.append(dict(t=k * DT, image=name, origin=pos.tolist(), axes=axes.tolist()))
        outputs.append(spin(device, controller, scan, k, samples))
    save(folder / "observation.json", dict(instruction=caption, intrinsic=lens.K.tolist(), frames=frames))


def run(spec, folder, relative, bank, port, training=False):
    os.environ["VLM_PORT"] = str(port)
    start_wall = time.monotonic()
    loc = spec["locoman"]
    if training != loc["scene"].startswith("demo_"):
        raise ValueError("mixed split")
    w = backend.world(spec)
    device = SimDevice(w)
    samples = []
    controller = start(device, samples)
    warmup = len(samples) - 1
    lens = device.lens()
    scan, ids = scan_cmd()
    archive = []
    outputs = []
    gaze = []
    limit = round(loc["seconds"] / DT)
    folder.mkdir(exist_ok=True, parents=True)
    packet = folder / "input"
    save(
        packet / "calibration.json",
        dict(K=lens.K.tolist(), mount=lens.mount.tolist(), quat=lens.quat.tolist()),
    )
    with backend.Camera(w) as camera:
        acquire(
            device, camera, controller, scan, ids, lens, loc["instruction"], packet, samples, archive, outputs
        )
        # The simulator clock stops here. Planning sees only the display packet and the two locked libraries.
        cmd, anchors, decision = client.plan(packet, folder / "plan", relative, bank)
        nscan = len(archive)
        horizon = limit if not training else min(limit, nscan + len(cmd.ref) + 10)
        for tick in range(nscan, horizon):
            k = min(tick - nscan, len(cmd.ref) - 1)
            archive.append((device.d.qpos.copy(), device.d.qvel.copy()))
            if k in anchors:
                image = device.rgb(camera)
                delta = client.visual_delta(anchors.pop(k), image, controller.odom, lens)
                client.adjust(cmd, k, delta)
                photo = f"check_{k:04d}.png"
                Image.fromarray(image).save(packet / photo)
                gaze.append(dict(sample=k, image=photo, delta=delta.tolist()))
            outputs.append(spin(device, controller, cmd, k, samples))
        archive.append((device.d.qpos.copy(), device.d.qvel.copy()))
    if not np.isfinite(device.d.qpos).all() or any(warning.number for warning in device.d.warning):
        raise FloatingPointError("MuJoCo numerical warning during trial")
    if abs(device.d.time - (warmup + horizon) * DT) > 1e-6:
        raise ValueError("non-continuous dynamics")
    qpos, qvel = map(np.stack, zip(*archive))
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise FloatingPointError("nonfinite simulation")
    np.savez_compressed(folder / "archive.npz", qpos=qpos, qvel=qvel)
    body, hands = map(np.stack, zip(*outputs))
    # Keep a separate replayable packet. No privileged observations in this file.
    np.savez_compressed(
        folder / "local.npz",
        joint=np.stack([r.joint for r in samples]),
        rate=np.stack([r.rate for r in samples]),
        gyro=np.stack([r.gyro for r in samples]),
        delta=np.stack([r.delta for r in samples[1:]]),
        warmup=warmup,
        body=body,
        hands=hands,
    )
    save(folder / "gaze.json", gaze)
    save(folder / "environment.json", spec)
    report = dict(
        elapsed_s=round(time.monotonic() - start_wall, 3),
        duration=horizon * DT,
        warmup=warmup,
        scan=nscan,
        route=decision["route"],
        program=decision["program"],
        training=training,
        hashes={str(p.relative_to(folder)): checksum(p) for p in sorted(folder.rglob("*")) if p.is_file()},
    )
    save(folder / "complete.part", report)
    (folder / "complete.part").replace(folder / "complete.json")
    return report


def certify(folder, bank):
    # Replay policy outputs in a robot-only process from raw encoder and IMU measurements.
    from s2b.onboard.body import Sample, Tracker, standby

    with np.load(folder / "local.npz", allow_pickle=False) as data:
        measurements = {name: data[name] for name in ("joint", "rate", "gyro", "delta", "warmup")}
        recorded, hand = data["body"], data["hands"]
    scan, _ = scan_cmd()
    cmd, anchors = client.compile_program(read(folder / "plan/decision.json"), bank)
    ctrl = Tracker()
    hold = standby(ctrl.odom.w)
    gaze = read(folder / "gaze.json")
    corrections = {r["sample"]: r for r in gaze}
    from s2b.onboard.body import Lens

    # Rig intrinsics are in the RGB packet. The mount is the known per-rig head camera calibration.
    if anchors:
        cal = read(folder / "input/calibration.json")
        lens = Lens(*(np.array(cal[k]) for k in ("K", "mount", "quat")))
    for j, q in enumerate(measurements["joint"][:-1]):
        sample = Sample(
            q,
            measurements["rate"][j],
            measurements["gyro"][j],
            measurements["delta"][j - 1] if j else np.empty((0, 3)),
        )
        ctrl.odom.update(sample)
        i = j - int(measurements["warmup"])
        if i < 0:
            ctrl.act(hold, 0)
            continue
        k = min(i - len(scan.ref) + 1, len(cmd.ref) - 1)
        plan = scan if k < 0 else cmd
        if k in anchors:
            item = corrections[k]
            image = np.array(Image.open(folder / "input" / item["image"]))
            delta = client.visual_delta(anchors.pop(k), image, ctrl.odom, lens)
            np.testing.assert_allclose(delta, item["delta"], atol=1.0e-8)
            client.adjust(cmd, k, delta)
        target, grip = ctrl.act(plan, i if k < 0 else k)
        if not np.array_equal(target, recorded[i]) or not np.array_equal(grip, hand[i]):
            raise ValueError(f"control mismatch at {i}")
    return dict(exact=True, ticks=len(recorded), looks=len(gaze))
