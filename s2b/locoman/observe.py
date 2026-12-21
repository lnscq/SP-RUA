"""Export a single RGB camera stream and an instruction for a separate planning process."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.onboard.body import DT, Tracker, standby, sweep

from .audit import integrate
from .device import SimDevice
from .placement import PLACEMENTS, placed
from .scene import TASKS, WARMUP


def start(device, record=None):
    ctrl = Tracker()
    reading = device.sample()
    ctrl.odom.update(reading)
    if record is not None:
        record.append(reading)
    hold = standby(ctrl.odom.w)
    for i in range(WARMUP):
        device.advance(ctrl.act(hold, 0))
        reading = device.sample()
        ctrl.odom.update(reading)
        if record is not None:
            record.append(reading)
    return ctrl


def capture(device, ctrl, cam):
    look, times = sweep()
    observations = {}
    for i in range(len(look.ref) - 1):
        if i in times:
            xyz, mat = ctrl.odom.camera(device.lens())
            observations[i] = (device.rgb(cam), xyz, mat)
        device.advance(ctrl.act(look, i))
        ctrl.odom.update(device.sample())
    return observations


def observe(task, scene, dst, mode, pose="home"):
    dst.mkdir(parents=True, exist_ok=False)
    w = placed(task, scene, pose)
    integrate(w, mode)
    device = SimDevice(w)
    ctrl = start(device)
    with device.open_camera() as view:
        frames = capture(device, ctrl, view)
    photos = []
    for i, (rgb, xyz, mat) in frames.items():
        f = f"rgb_{i:04d}.png"
        Image.fromarray(rgb).save(dst / f)
        photos.append(dict(t=i * DT, image=f, origin=xyz.tolist(), axes=mat.tolist()))
    save(
        dst / "observation.json",
        dict(
            instruction=w.scene["locoman"]["instruction"], intrinsic=device.lens().K.tolist(), frames=photos
        ),
    )
    print(
        task,
        "camera baseline (m)",
        round(float(np.linalg.norm(np.subtract(*[v[1] for v in list(frames.values())[1:]]))), 4),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scene", default="scene_10")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--pose", choices=PLACEMENTS, default="home")
    p.add_argument("--mode", choices=("native", "standard"), default="native")
    a = p.parse_args()
    for task in a.tasks:
        observe(task, a.scene, a.output / task, a.mode, a.pose)


if __name__ == "__main__":
    main()
