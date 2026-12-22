"""Re-execute commands from the sensor stream and recorded VLM responses on a robot-only FK model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.experience import policy
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.body import Lens, Sample, Tracker, standby
from s2b.onboard.reflect import read
from s2b.rua.episode import scan_cmd
from s2b.subgoal.supervisor import Supervisor

STORE = ROOT / "results/subgoal"
LOCK = ROOT / "results/rua_live/pass1"


def sensors(folder):
    with np.load(folder / "local.npz", allow_pickle=False) as data:
        stream = {
            k: data[k] for k in ("joint", "rate", "gyro", "delta", "warmup", "fingers", "body", "hands")
        }
    for j, q in enumerate(stream["joint"][:-1]):
        i = j - int(stream["warmup"])
        sample = Sample(
            q, stream["rate"][j], stream["gyro"][j], stream["delta"][j - 1] if j else np.empty((0, 3))
        )
        yield i, sample, stream


def check(folder, temp, limit, mode, library):
    packet = folder / "input"
    scan, ids = scan_cmd()
    nscan = len(scan.ref) - 1
    cal = read(packet / "calibration.json")
    lens = Lens(*(np.array(cal[key]) for key in ("K", "mount", "quat")))
    ctrl = Tracker()
    hold = standby(ctrl.odom.w)
    bank = library / "bank"
    memory = read(library / "relative.json")
    gaze = read(folder / "gaze.json")
    opening = read(packet / "observation.json")
    record = read(folder / "plan/decision.json")
    used = 0
    runner = None
    calls = 0
    for i, sample, stream in sensors(folder):
        ctrl.odom.update(sample)
        if i < 0:
            ctrl.act(hold, 0)
            continue
        if i < nscan:
            if i in ids:
                frame = opening["frames"][ids.index(i)]
                o, a = ctrl.odom.camera(lens)
                np.testing.assert_array_equal(o, frame["origin"])
                np.testing.assert_array_equal(a, frame["axes"])
            target, digits = ctrl.act(scan, i)
        else:
            if runner is None:
                runner = policy.compile_program(record, bank, memory)
                if mode != "v2":
                    runner_type = Supervisor
                    if mode == "repair":
                        from s2b.replan.supervisor import RepairSupervisor

                        runner_type = RepairSupervisor
                    runner = runner_type(
                        runner,
                        record,
                        packet,
                        temp,
                        bank,
                        memory,
                        nscan,
                        limit,
                        replay=folder / "plan/agent",
                        mode=mode,
                    )
            k = min(i - nscan, len(runner.cmd.ref) - 1)
            image = None
            if runner.needs_image(k):
                item = gaze[used]
                if item["sample"] != k or item["image"] != f"check_{k:04d}.png":
                    raise ValueError("unexpected camera time")
                image = np.asarray(Image.open(packet / item["image"]))
                used += 1
            delta = runner.step(k, ctrl.odom, stream["fingers"][i - nscan], image, lens)
            if image is not None:
                np.testing.assert_array_equal(delta, item["delta"])
            cmd = runner.cmd if mode == "v2" else runner.committed(k)
            target, digits = ctrl.act(cmd, k)
        if not np.array_equal(target, stream["body"][i]) or not np.array_equal(digits, stream["hands"][i]):
            raise AssertionError(f"action divergence at {i}")
    if (
        used != len(gaze)
        or runner.changes != read(folder / "changes.json")
        or runner.cmd.phases != read(folder / "phases.json")
    ):
        raise ValueError("different camera or execution history")
    if mode != "v2":

        def comparable(events):
            return [{k: v for k, v in e.items() if k != "wall_s"} for e in events]

        if comparable(runner.planner.history) != comparable(read(folder / "plan/agent/timeline.json")):
            raise ValueError("decisions changed")
        calls = len(runner.planner.history)
    return {"exact": True, "steps": len(stream["body"]), "looks": used, "reviews_including_start": calls}


def audit(folder, library=LOCK):
    manifest = read(folder / "complete.json")
    for name, digest in manifest["hashes"].items():
        if checksum(folder / name) != digest:
            raise ValueError(f"file changed: {name}")
    meta = read(folder / "result.json")
    with TemporaryDirectory(dir=STORE) as scratch:
        result = check(folder, Path(scratch), round(meta["seconds"] * 50), meta["mode"], library)
    assert result["steps"] == meta["control_steps"]
    save(folder / "replay.json", result)
    print(folder.parent.name, folder.name, result, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("patterns", nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--library", type=Path, default=LOCK)
    args = p.parse_args()
    jobs = [f.parent for pattern in args.patterns for f in sorted(STORE.glob(pattern + "/complete.json"))]
    if not jobs:
        p.error("no complete runs")
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [pool.submit(audit, folder, args.library) for folder in jobs]
        for job in tasks:
            job.result()
