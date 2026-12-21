"""Run a skill using only device samples. Archive simulator states for later independent scoring."""

import hashlib
import json
import time
from functools import lru_cache

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.curves import rot
from s2b.model import DT
from s2b.onboard.body import sweep
from s2b.onboard.skills import compile_skill, layout

from .audit import integrate
from .device import SimDevice
from .episode import jsonable
from .observe import start
from .placement import placed


@lru_cache(5)
def world(task, scene, mode, pose="home"):
    model = placed(task, scene, pose)
    physics = integrate(model, mode)
    return model, physics


@lru_cache(1)
def scanner():
    return sweep()


def digest(photo):
    return hashlib.sha256(photo.tobytes()).hexdigest()


def execute(task, scene, mode, features, weights, expected, folder, verify=True, formal=False, pose="home"):
    """The client returns sensor data only. Offline files are separate from its response."""
    cmd, phases, marks = compile_skill(features, weights)
    if formal and not verify:
        raise ValueError("formal tests require scan verification")
    folder.mkdir(parents=True, exist_ok=False)
    w, physics = world(task, scene, mode, pose)
    device = SimDevice(w)
    cam = device.open_camera()
    raw = [] if formal else None
    ctrl = start(device, raw)
    look, checks = scanner()
    n0 = len(look.ref) - 1
    n = round(w.scene["locoman"]["seconds"] / DT) if formal else n0 + len(cmd.ref) - 1
    # The judge can be run after the entire control trace is sealed. No
    # checker, object handles, simulator contacts or render masks in this loop.
    labels = {i + n0: name for name, i in marks}
    if "drive" in cmd.phases:
        t1, t2 = cmd.phases["drive"]
        for i in range(round(t1 / DT) + 30, round(t2 / DT), 35):
            labels[n0 + i] = f"motion_{i:04d}"
    photos = []
    images = {}
    lens = device.lens()
    sensor = []
    data = []
    refs = []
    angles = []
    for i in range(n + 1):
        odom = ctrl.odom
        if i in checks and verify:
            rgb = device.rgb(cam)
            if digest(rgb) != expected[checks.index(i)]:
                raise ValueError(f"camera observation changed at tick {i}")
        if i in labels or i == n:
            photo = device.rgb(cam)
            xyz, axes = odom.camera(lens)
            name = labels.get(i, "last")
            images[name] = photo
            photos.append(dict(tick=i, name=name, origin=xyz.tolist(), axes=axes.tolist()))
        # Store the private dynamics trace on a separate track for rendering
        # and post-hoc scoring. It never goes into a controller or optimizer.
        data.append((device.d.qpos.copy(), device.d.qvel.copy()))
        palm = odom.poses[2:4, :3] + rot(odom.poses[2:4, 3:]).apply(odom.w.profile.palm)
        plan, k = (look, i) if i < n0 else (cmd, min(i - n0, len(cmd.ref) - 1))
        sensor.append((odom.poses.copy(), palm, device.finger_encoders(), plan.fingers[k]))
        refs.append(plan.ref[k])
        if i == n:
            break
        action = ctrl.act(plan, k)
        angles.append(action[0])
        device.advance(action)
        reading = device.sample()
        if raw is not None:
            raw.append(reading)
        odom.update(reading)
        if any(x.number for x in device.d.warning) or not np.isfinite(device.d.qpos).all():
            raise FloatingPointError(f"simulator warning at tick {i}")
    if raw is not None:
        np.savez_compressed(
            folder / "encoders.npz",
            joint=np.stack([s.joint for s in raw]),
            rate=np.stack([s.rate for s in raw]),
            gyro=np.stack([s.gyro for s in raw]),
            delta=np.stack([s.delta for s in raw[1:]]),
            warmup=len(raw) - len(sensor),
        )
    cam.r.close()
    poses, palm, fingers, targets = map(np.stack, zip(*sensor))
    qpos, qvel = map(np.stack, zip(*data))
    np.savez_compressed(folder / "archive.npz", qpos=qpos, qvel=qvel)
    np.savez_compressed(
        folder / "sensed.npz",
        poses=poses,
        palm=palm,
        fingers=fingers,
        targets=targets,
        ref=np.stack(refs),
        body_targets=np.stack(angles),
    )
    for name, photo in images.items():
        Image.fromarray(photo).save(folder / (name + ".png"))
    save(folder / "views.json", dict(K=lens.K.tolist(), images=photos))
    save(
        folder / "motion.json",
        jsonable(
            dict(
                weights=weights,
                features=features,
                phases=phases,
                compiled=cmd.stats,
                scan_steps=n0,
                matched_frames=expected if verify else [],
                clock=cmd.phases,
                sim_seconds=n * DT,
                verify=verify,
                formal=formal,
            )
        ),
    )
    save(folder / "environment.json", dict(scene=w.scene, physics=physics))
    return len(poses)


def trial(job):
    task, scene, mode, folder, features, weights, inputs, verify, formal, *pose = job
    t = time.monotonic()
    n = execute(task, scene, mode, features, weights, inputs, folder, verify, formal, *pose)
    return dict(frames=n, duration=time.monotonic() - t)


def expected(src):
    d = json.loads((src / "observation.json").read_text())
    return [digest(np.array(Image.open(src / f["image"]))) for f in d["frames"]]


def baseline(root, task, name):
    features = json.loads((root / "vision" / task / "features.json").read_text())
    return (
        task,
        "scene_10",
        "native",
        root / name / task,
        features,
        dict.fromkeys(layout(features), 0.0),
        expected(root / "input" / task),
        True,
        False,
    )
