"""Collect onboard left-camera keyframes and a replayable scan on training resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from s2b.agent import save
from s2b.locoman.device import SimDevice
from s2b.locoman.observe import start
from s2b.onboard.reflect import read
from s2b.rua import backend, episode

from .resets import TRAIN, ids, reset_world, setup


def capture(i, dst=None, perturb=None):
    if i in ids("validation"):
        raise ValueError("reserve validation resets for the locked comparison")
    dst = dst or TRAIN / "scan" / f"{i:06d}"
    if (dst / "experience.json").is_file():
        return read(dst / "experience.json")
    spec = setup(i, perturb)
    device = SimDevice(reset_world(spec))
    ctrl = start(device)
    scan, frames = episode.scan_cmd()
    lens = device.lens()
    packet = dst / "input"
    save(
        packet / "calibration.json",
        dict(K=lens.K.tolist(), mount=lens.mount.tolist(), quat=lens.quat.tolist()),
    )
    archive = []
    with backend.Camera(device.w) as camera:
        episode.acquire(
            device, camera, ctrl, scan, frames, lens, spec["locoman"]["instruction"], packet, [], archive, []
        )
    np.savez_compressed(dst / "archive.npz", qpos=np.stack([q for q, _ in archive] + [device.d.qpos]))
    save(dst / "environment.json", spec)
    row = dict(example=i, scan=len(archive), captured=list(frames))
    save(dst / "experience.json", row)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["train", "dev"])
    p.add_argument("--workers", type=int, default=26)
    a = p.parse_args()
    indices = ids(a.part)
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(capture, i): i for i in indices}
        for j, job in enumerate(as_completed(futures), 1):
            result = job.result()
            print(j, len(indices), result["example"], flush=True)
