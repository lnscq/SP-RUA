"""Check a sealed live RUA run. No robot actions, new inferences, trial retries or result edits."""

import argparse
import io
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from s2b.locoman.episode import jsonable
from s2b.locoman.freeze import checksum
from s2b.locoman.scene import WARMUP, checker
from s2b.model import DT, ROOT
from s2b.onboard.reflect import read
from s2b.rua import backend, reference
from scripts.experience_live import official, physics
from scripts.experience_rua import RUN, batch, locked, verify


class Playback(reference.Cursor):
    """Replay archived states without mj_step. Use upstream fall and foot checks."""

    fallen = physics.Physics.fallen
    feet_on_floor = physics.Physics.feet_on_floor

    def __init__(self, world, qpos, qvel, gyro):
        self.gyro = gyro
        super().__init__(world, qpos, qvel)

    def place(self):
        super().place()
        if not np.array_equal(self.data.sensor("imu_ang_vel").data, self.gyro[self.index]):
            raise ValueError(f"gyro does not match archived state at {self.index}")


def check_trace(src):
    spec = read(src / "environment.json")
    original = read(src / "result.json")
    n = original["control_steps"]
    w = backend.world(spec)
    limit = physics.integer_steps(spec["locoman"]["seconds"], DT, "timeout")
    with np.load(src / "timing.npz", allow_pickle=False) as time:
        np.testing.assert_array_equal(time["ticks"], np.arange(n))
        np.testing.assert_array_equal(time["elapsed"], np.arange(n) * DT)
        latency = time["inference"]
        if latency.shape != (n,) or not np.isfinite(latency).all() or (latency < 0).any():
            raise ValueError("invalid synchronous inference trace")
    with np.load(src / "archive.npz", allow_pickle=False) as a:
        q, v = a["qpos"], a["qvel"]
    if (
        q.shape != (n + 1, w.m.nq)
        or v.shape != (n + 1, w.m.nv)
        or not np.isfinite(q).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("incomplete state history")
    with np.load(src / "chunks/000000_observation.npz", allow_pickle=False) as a:
        d = mj.MjData(w.m)
        mj.mj_setState(w.m, d, a["integration_state"], mj.mjtState.mjSTATE_INTEGRATION)
        np.testing.assert_array_equal(q[0], d.qpos)
        np.testing.assert_array_equal(v[0], d.qvel)
        if (
            int(a["control_step"]) != 0
            or int(a["physics_step"]) != WARMUP * 40
            or abs(d.time - WARMUP * DT) > 1e-8
        ):
            raise ValueError("wrong initial clock")
    with np.load(src / "local.npz", allow_pickle=False) as log:
        gyro = log["gyro"][WARMUP:]
        if len(gyro) != n + 1:
            raise ValueError("incorrect gyro count")
        np.testing.assert_array_equal(q[:, w.q], log["joint"][WARMUP:])
        np.testing.assert_array_equal(v[:, w.v], log["rate"][WARMUP:])
        np.testing.assert_array_equal(q[read(src / "complete.json")["scan"] : -1, w.fq], log["fingers"])
    playback = Playback(w, q, v, gyro)
    if playback.feet_on_floor() != original["feet_on_floor_after_warmup"]:
        raise ValueError("stance differs")
    scratch = ROOT / ".local/tmp"
    scratch.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=scratch) as folder, redirect_stdout(io.StringIO()):
        path = Path(folder)
        (path / "chunks").mkdir()
        cursor = reference.TraceAdapter(path, 1)
        again = official.run_loop(
            playback,
            cursor,
            cursor,
            cursor,
            cursor,
            checker(w),
            cursor,
            execute_steps=1,
            timeout_steps=limit,
            fall_height=0.4,
            fall_hold_steps=25,
            record_chunks=False,
            log_every=100000,
            continue_after_success=False,
        )
    mismatch = [key for key, value in jsonable(again).items() if original.get(key) != value]
    if mismatch or playback.index != n:
        raise ValueError(f"inconsistent live and archived upstream results {src.name}, {mismatch}")
    return dict(
        matched=True,
        episode=src.name,
        source=checksum(src / "result.json"),
        states=len(q),
        identical_fields=sorted(again),
        scheduler=checksum(Path(official.run_loop.__code__.co_filename)),
        replay="recorded states only, no integration or policy calls",
    )


def audited(root, row, digest):
    if verify(root, row) != digest:
        raise ValueError("seal mismatch")
    src = batch.folder(root, row)
    proof = check_trace(src)
    batch.atomic(src / "rescore.json", proof)
    return proof


def replay(root, workers):
    schedule = locked(root)
    digests = batch.sealed(root)
    matched = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(audited, root, r, digests[str(r["id"])]): r["id"] for r in schedule}
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                matched.append(f.result())
            except Exception as exc:
                raise RuntimeError(f"trace mismatch at {jobs[f]}") from exc
            if i % 30 == 0:
                print(i, len(jobs), "traces verified", flush=True)
    by_id = sorted(matched, key=lambda v: v["episode"])
    if [int(r["episode"]) for r in by_id] != list(range(720)):
        raise ValueError("missing audit")
    report = dict(
        episodes=len(by_id),
        states=sum(r["states"] for r in by_id),
        all_matched=all(r["matched"] for r in by_id),
        seal=checksum(root / "sealed.json"),
        summary=checksum(root / "summary.json"),
    )
    batch.atomic(root / "replay_check.json", dict(**report, records=by_id))
    print(report, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("check", choices=["replay", "world", "actions", "all"])
    p.add_argument("--root", type=Path, default=RUN)
    p.add_argument("--workers", type=int, default=12)
    opt = p.parse_args()
    root = opt.root.resolve()
    if not (root / "summary.json").is_file():
        raise FileNotFoundError("aggregate the complete batch first")
    locked(root)
    batch.sealed(root)
    if opt.check in ("replay", "all"):
        replay(root, opt.workers)
    for action in ("world", "actions"):
        if opt.check not in (action, "all"):
            continue
        if action == "world":
            from scripts import check_rua_world as command
        else:
            from scripts import experience_audit as command
        with patch.object(
            sys, "argv", [command.__name__, "--root", str(root), "--workers", str(opt.workers)]
        ):
            command.main()


if __name__ == "__main__":
    main()
