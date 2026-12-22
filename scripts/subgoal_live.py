"""Training-only harness for paired live rollouts. Never writes to the sealed V2 directory."""

import argparse
import io
import os
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from s2b.agent import save
from s2b.experience import resets
from s2b.locoman.episode import jsonable
from s2b.locoman.freeze import checksum
from s2b.locoman.scene import WARMUP, checker, validate_progress
from s2b.model import DT, ROOT
from s2b.onboard.body import Sample
from s2b.onboard.reflect import read
from s2b.rua import backend
from scripts.experience_live import (
    G1,
    Capture,
    Control,
    Recorder,
    encode,
    official,
    physics,
)

STORE = ROOT / "results/subgoal"
LOCK = ROOT / "results/rua_live/pass1"


class Equipment(G1):
    """Optional post-scan disturbance. Only the equipment knows if it is enabled.

    Apply a short, open-loop lift and lateral acceleration, followed by braking.
    No changes to qpos, qvel, contacts, integrator, controller, observation or clock.
    All free non-robot bodies receive the same acceleration at their centre of mass.
    """

    def __init__(self, w, offset):
        super().__init__(w)
        if not w.scene["locoman"]["scene"].startswith("demo_") or np.linalg.norm(offset) > 0.12:
            raise ValueError("training only")
        joints = np.flatnonzero(
            (self.model.jnt_type == mj.mjtJoint.mjJNT_FREE) & (self.model.jnt_qposadr != 0)
        )
        roots = self.model.jnt_bodyid[joints]
        # Imported free joints often sit on a lightweight parent with most mass
        # in fixed children. Distribute the pulse across every descendant.
        self.moving = np.flatnonzero(np.isin(self.model.body_rootid, roots) & (self.model.body_mass > 0))
        if np.any(offset) and not len(self.moving):
            raise ValueError("no free objects")
        self.offset = Rotation.from_euler("z", w.scene["root_yaw"]).apply([*offset, 0.0])

    def step(self, target, hands):
        j = len(self.outputs) - 205
        if np.any(self.offset) and 0 <= j < 16:
            # 0.32 s of flight. The four vertical segments return to the same support.
            acc = (1 if j < 8 else -1) * self.offset / (8 * DT) ** 2
            acc[2] += 9.81 + (1 if j < 4 or j >= 12 else -1) * 1.5
            self.data.xfrc_applied[self.moving, :3] = self.model.body_mass[self.moving, None] * acc
            try:
                super().step(target, hands)
            finally:
                self.data.xfrc_applied[self.moving, :3] = 0.0
        else:
            super().step(target, hands)


class Interactive(Control):
    def __init__(self, *args, limit, mode):
        super().__init__(*args)
        self.limit = limit
        self.mode = mode

    def infer(self, observation):
        if self.tick < self.nscan:
            token = super().infer(observation)
            if self.tick == self.nscan:
                from s2b.subgoal.supervisor import Supervisor

                runner_type = Supervisor
                if self.mode == "repair":
                    from s2b.replan.supervisor import RepairSupervisor

                    runner_type = RepairSupervisor
                self.runner = runner_type(
                    self.runner,
                    self.decision,
                    self.packet,
                    self.dest,
                    self.bank,
                    self.memory,
                    self.nscan,
                    self.limit,
                    mode=self.mode,
                )
            return token
        if self.pending is not None:
            raise ValueError("unconsumed command")
        state = observation["state"]
        self.ctrl.odom.update(
            Sample(*(state[k] for k in ("body_q", "body_dq", "angular_velocity", "delta")))
        )
        photo = observation["video"].get("head_camera_left")
        rgb = photo[0, 0] if photo is not None else None
        k = min(self.tick - self.nscan, len(self.runner.cmd.ref) - 1)
        if rgb is not None:
            name = f"check_{k:04d}.png"
            Image.fromarray(rgb).save(self.packet / name)
        delta = self.runner.step(k, self.ctrl.odom, state["digits"], rgb, self.lens)
        if rgb is not None:
            self.gaze.append({"sample": k, "image": name, "delta": delta})
        self.pending = self.ctrl.act(self.runner.committed(k), k)
        self.tick += 1
        token, closed = encode(*self.pending)
        return {
            "motion_token": token[None],
            "left_hand_close": closed[:1],
            "right_hand_close": closed[1:],
        }


def run(i, folder, mode, offset, port, library=LOCK):
    if i not in resets.ids("dev") + resets.ids("validation") or mode not in (
        "v2",
        "agent",
        "geometry",
        "repair",
    ):
        raise ValueError("requires a training dev or validation reset")
    spec = resets.setup(i)
    loc = spec["locoman"]
    folder = Path(folder)
    if not folder.resolve().is_relative_to(STORE.resolve()):
        raise ValueError("invalid result path")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "chunks").mkdir()
    save(folder / "environment.json", spec)
    save(
        folder / "condition.json",
        {
            "mode": mode,
            "offset_m": list(offset),
            "pulse_start_s": 4.10,
            "pulse_duration_s": 0.32,
            "split": "dev" if i in resets.ids("dev") else "validation",
            "training_only": True,
        },
    )
    os.environ["VLM_PORT"] = str(port)
    start = time.monotonic()
    w = backend.world(spec)
    device = Equipment(w, offset)
    lens = device.device.lens()
    packet = folder / "input"
    save(
        packet / "calibration.json",
        {"K": lens.K.tolist(), "mount": lens.mount.tolist(), "quat": lens.quat.tolist()},
    )
    limit = physics.integer_steps(loc["seconds"], DT, "timeout")
    args = (
        lens,
        loc["instruction"],
        packet,
        folder / "plan",
        read(library / "relative.json"),
        library / "bank",
    )
    controller = Interactive(*args, limit=limit, mode=mode) if mode != "v2" else Control(*args)
    standard = SimpleNamespace(initial_pose="dataset", fall_height=0.4)
    warm = physics.integer_steps(0.4, DT, "settle-seconds")
    assert warm == WARMUP == 20
    log = Recorder(folder)
    criterion = checker(w)
    with backend.Camera(w) as camera:
        sensor = Capture(device.device, camera, controller)
        stance = official.warmup(device, controller, standard, warm)
        with redirect_stdout(io.StringIO()):
            outcome = official.run_loop(
                device,
                controller,
                controller,
                controller,
                sensor,
                criterion,
                log,
                execute_steps=1,
                timeout_steps=limit,
                fall_height=standard.fall_height,
                fall_hold_steps=physics.integer_steps(0.5, DT, "fall-hold"),
                record_chunks=False,
                continue_after_success=False,
                log_every=100000,
                on_chunk=log.events.append,
            )
    n = outcome["control_steps"]
    assert log.steps == n == controller.tick == device.control_steps - WARMUP and 0 < n <= limit
    assert outcome["physics_steps"] == n * 40 and abs(device.data.time - (warm + n) * DT) < 1e-7
    device.finish(folder, controller.nscan)
    chk = outcome["criteria"]
    decision = controller.decision
    result = jsonable(
        dict(
            **loc,
            **outcome,
            training=True,
            mode=mode,
            mujoco_version=mj.__version__,
            warmup_steps=warm,
            physics_substeps=device.substeps,
            score=chk["normalized_score"],
            completed_atomic_steps=chk["completed_atomic_steps"],
            total_atomic_steps=chk["total_atomic_steps"],
            completed=validate_progress(chk),
            route=decision["route"],
            program=decision["program"],
            persistent=bool(getattr(criterion, "persistent_success", False)),
            feet_on_floor_after_warmup=stance["feet_on_floor_after_warmup"],
            control_dt=DT,
            physics_dt=device.dt,
        )
    )
    save(folder / "result.json", result)
    if controller.runner is None:
        save(
            packet / "observation.json",
            {
                "instruction": controller.caption,
                "intrinsic": lens.K.tolist(),
                "frames": controller.frames,
            },
        )
        save(folder / "plan/decision.json", decision)
    save(
        folder / "phases.json",
        controller.runner.cmd.phases if controller.runner else {},
    )
    save(folder / "changes.json", controller.runner.changes if controller.runner else [])
    save(folder / "gaze.json", controller.gaze)
    np.savez_compressed(
        folder / "timing.npz",
        ticks=np.array([e["start_step"] for e in log.events]),
        elapsed=np.array([e["capture_eval_time"] for e in log.events]),
        inference=np.array([e["inference_seconds"] for e in log.events]),
    )
    report = {
        "elapsed_s": round(time.monotonic() - start, 3),
        "duration": n * DT,
        "warmup": warm,
        "scan": controller.nscan,
        "route": decision["route"],
        "program": decision["program"],
        "training": True,
        "status": result["status"],
        "completed": chk["completed_atomic_steps"],
        "total": chk["total_atomic_steps"],
        "hashes": {
            str(p.relative_to(folder)): checksum(p) for p in sorted(folder.rglob("*")) if p.is_file()
        },
    }
    save(folder / "complete.part", report)
    (folder / "complete.part").replace(folder / "complete.json")
    print(folder.name, {k: v for k, v in report.items() if k != "hashes"}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--mode", choices=["v2", "agent", "geometry", "repair"], nargs="+", default=["agent"])
    p.add_argument("--offset", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"))
    p.add_argument("--port", type=int, default=18700)
    p.add_argument("--library", type=Path, default=LOCK)
    a = p.parse_args()
    for i in a.ids:
        for mode in a.mode:
            folder = STORE / a.group / f"{i:06d}_{mode}"
            run(i, folder, mode, a.offset, a.port, a.library)


if __name__ == "__main__":
    main()
