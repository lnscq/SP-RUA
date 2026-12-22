"""One uninterrupted G1 trial. No checker output, world poses or object IDs go to the client."""

import os
import time

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.locoman.device import SimDevice
from s2b.locoman.freeze import checksum
from s2b.locoman.observe import start
from s2b.model import DT
from s2b.onboard.reflect import read
from s2b.rua import backend
from s2b.rua.episode import acquire, scan_cmd, spin

from . import policy
from .resets import reset_world


def run(spec, folder, relative, bank, port, training=False, *, baseline=False):
    os.environ["VLM_PORT"] = str(port)
    start_wall = time.monotonic()
    loc = spec["locoman"]
    if training != loc["scene"].startswith("demo_"):
        raise ValueError("mixed split")
    w = reset_world(spec) if training else backend.world(spec)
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
        runner, decision = policy.plan(packet, folder / "plan", relative, bank, baseline)
        cmd = runner.cmd
        nscan = len(archive)
        # All evaluation and validation episodes are timed identically. No extension for a longer skill.
        horizon = limit
        sensors = []
        for tick in range(nscan, horizon):
            k = min(tick - nscan, len(cmd.ref) - 1)
            archive.append((device.d.qpos.copy(), device.d.qvel.copy()))
            q = device.finger_encoders()
            sensors.append(q)
            rgb = device.rgb(camera) if runner.needs_image(k) else None
            delta = runner.step(k, controller.odom, q, rgb, lens)
            if rgb is not None:
                photo = f"check_{k:04d}.png"
                Image.fromarray(rgb).save(packet / photo)
                gaze.append(dict(sample=k, image=photo, delta=delta))
            outputs.append(spin(device, controller, cmd, k, samples))
        archive.append((device.d.qpos.copy(), device.d.qvel.copy()))
    save(folder / "changes.json", runner.changes)
    save(folder / "phases.json", cmd.phases)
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
        fingers=np.stack(sensors),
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


def certify(folder, bank, memory):
    # Replay policy outputs in a robot-only process from raw encoder and IMU measurements.
    from s2b.onboard.body import Sample, Tracker, standby

    with np.load(folder / "local.npz", allow_pickle=False) as data:
        measurements = {name: data[name] for name in ("joint", "rate", "gyro", "delta", "warmup")}
        fingers = data["fingers"]
        recorded, hand = data["body"], data["hands"]
    scan, _ = scan_cmd()
    runner = policy.compile_program(read(folder / "plan/decision.json"), bank, memory)
    cmd = runner.cmd
    ctrl = Tracker()
    hold = standby(ctrl.odom.w)
    gaze = read(folder / "gaze.json")
    used = 0
    from s2b.onboard.body import Lens

    cal = read(folder / "input/calibration.json")
    lens = Lens(*(np.array(cal[key]) for key in ("K", "mount", "quat")))
    nscan = len(scan.ref) - 1
    if fingers.shape != (len(recorded) - nscan, 12) or not np.isfinite(fingers).all():
        raise ValueError("invalid finger encoders")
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
        if k >= 0:
            image = None
            if runner.needs_image(k):
                item = gaze[used]
                if item["sample"] != k or item["image"] != f"check_{k:04d}.png":
                    raise ValueError("observation mismatch")
                image = np.array(Image.open(folder / "input" / item["image"]))
                used += 1
            delta = runner.step(k, ctrl.odom, fingers[i - nscan], image, lens)
            if image is not None:
                np.testing.assert_array_equal(delta, item["delta"])
        target, grip = ctrl.act(plan, i if k < 0 else k)
        if not np.array_equal(target, recorded[i]) or not np.array_equal(grip, hand[i]):
            raise ValueError(f"control mismatch at {i}")
    if (
        used != len(gaze)
        or runner.changes != read(folder / "changes.json")
        or cmd.phases != read(folder / "phases.json")
    ):
        raise ValueError("different observation or execution history")
    return dict(exact=True, ticks=len(recorded), looks=used)
