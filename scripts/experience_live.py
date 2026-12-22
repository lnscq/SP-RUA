"""G1 + O6 device adapter for LocoMan's unchanged synchronous MuJoCo control loop."""

import io
import os
import time
from contextlib import redirect_stdout
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.experience import policy
from s2b.locoman.device import SimDevice
from s2b.locoman.episode import jsonable
from s2b.locoman.freeze import checksum
from s2b.locoman.scene import WARMUP, checker, validate_progress
from s2b.model import DT
from s2b.onboard.body import Sample, Tracker, standby
from s2b.rua import backend
from s2b.rua.episode import scan_cmd
from scripts.experience_upstream import load

official, metrics, physics = load()


def encode(body, hands):
    """The official Chunk transports a bounded 64-vector. Preserve the native target precision locally."""
    value = np.concatenate((body, hands))
    if value.shape != (41,) or not np.isfinite(value).all():
        raise ValueError("invalid native target")
    token = np.pad(value / (1.0 + np.abs(value)), (0, 23)).astype(np.float32)
    binary = (hands.reshape(2, 6)[:, 2:].mean(1) > 0.5).astype(np.int32)
    return token, binary


class G1(physics.Physics):
    """Only robot actuation and sensing differ. Inherit the publisher's fall, foot and state checks."""

    def __init__(self, w):
        self.device = SimDevice(w)
        self.model = w.m
        self.data = self.device.d
        self.pelvis = self.model.body("pelvis").id
        self.state_spec = mj.mjtState.mjSTATE_INTEGRATION
        self.state_size = mj.mj_stateSize(self.model, self.state_spec)
        self.dt = float(self.model.opt.timestep)
        self.control_dt = DT
        self.substeps = physics.integer_steps(DT, self.dt, "control-dt")
        assert self.substeps == self.device.count == 40 and DT == 0.02
        self.physics_steps = self.control_steps = 0
        self.samples = [self.device.sample()]
        self.archive = []
        self.outputs = []
        self.fingers = []

    def state(self):
        r = self.samples[-1]
        return dict(
            body_q=r.joint,
            body_dq=r.rate,
            angular_velocity=r.gyro,
            gravity=None,
            delta=r.delta,
            digits=self.device.finger_encoders(),
        )

    def advance(self, command):
        self.device.advance(command)
        self.samples.append(self.device.sample())
        self.physics_steps += self.substeps
        self.control_steps += 1
        if any(r.number for r in self.data.warning) or not np.isfinite(self.data.qpos).all():
            raise FloatingPointError("MuJoCo integration error")

    def standing_step(self, controller):
        controller.ctrl.odom.update(self.samples[-1])
        action = controller.ctrl.act(controller.hold, 0)
        self.advance(action)
        return action, None

    def store(self):
        self.archive.append((self.data.qpos.copy(), self.data.qvel.copy()))

    def step(self, target, hands):
        body, digits = target
        if not np.array_equal(encode(body, digits)[1], hands):
            raise ValueError("hand state mismatch")
        self.fingers.append(self.device.finger_encoders())
        self.store()
        self.outputs.append(target)
        self.advance(target)

    def finish(self, dst, nscan):
        self.store()
        qpos, qvel = map(np.stack, zip(*self.archive))
        if not np.isfinite(qvel).all():
            raise FloatingPointError("invalid trajectory")
        np.savez_compressed(dst / "archive.npz", qpos=qpos, qvel=qvel)
        body, hands = map(np.stack, zip(*self.outputs))
        np.savez_compressed(
            dst / "local.npz",
            warmup=WARMUP,
            body=body,
            hands=hands,
            joint=np.stack([r.joint for r in self.samples]),
            rate=np.stack([r.rate for r in self.samples]),
            gyro=np.stack([r.gyro for r in self.samples]),
            delta=np.stack([r.delta for r in self.samples[1:]]),
            fingers=np.asarray(self.fingers[nscan:]).reshape(-1, 12),
        )


class Capture:
    def __init__(self, device, camera, controller):
        self.device = device
        self.camera = camera
        self.controller = controller

    def render(self, data):
        # The camera is event sampled. Unsampled ticks supply only encoder/IMU fields.
        return self.device.rgb(self.camera) if self.controller.request_image() else None


class Control:
    """Frozen robot policy. No simulation object, criteria or score lives on this side of the adapter."""

    def __init__(self, lens, instruction, packet, dest, memory, bank):
        self.lens = lens
        self.caption = instruction
        self.packet = packet
        self.dest = dest
        self.memory = memory
        self.bank = bank
        self.ctrl = Tracker()
        self.hold = standby(self.ctrl.odom.w)
        self.scan, self.ids = scan_cmd()
        self.nscan = len(self.scan.ref) - 1
        self.frames = []
        self.runner = None
        self.decision = dict(route="scan", program="scan")
        self.gaze = []
        self.tick = 0
        self.pending = None

    def reset(self):
        if self.tick or self.frames:
            raise ValueError("only one uninterrupted attempt")

    def build(self, rgb, state, sim_time):
        fields = {k: v for k, v in state.items() if v is not None}
        return dict(
            state=fields,
            video={} if rgb is None else {"head_camera_left": rgb[None, None]},
            q=state["body_q"],
            timestamps=np.array([sim_time]),
        )

    def request_image(self):
        if self.tick < self.nscan:
            return self.tick in self.ids
        return self.runner.needs_image(min(self.tick - self.nscan, len(self.runner.cmd.ref) - 1))

    def infer(self, observation):
        if self.pending is not None:
            raise ValueError("unconsumed command")
        state = observation["state"]
        self.ctrl.odom.update(Sample(*(state[k] for k in ("body_q", "body_dq", "angular_velocity", "delta"))))
        photo = observation["video"].get("head_camera_left")
        rgb = photo[0, 0] if photo is not None else None
        if self.tick < self.nscan:
            k = self.tick
            cmd = self.scan
            if k in self.ids:
                position, axes = self.ctrl.odom.camera(self.lens)
                name = f"rgb_{k:04d}.png"
                Image.fromarray(rgb).save(self.packet / name)
                self.frames.append(dict(t=k * DT, image=name, origin=position.tolist(), axes=axes.tolist()))
            if k == self.nscan - 1:
                save(
                    self.packet / "observation.json",
                    dict(instruction=self.caption, intrinsic=self.lens.K.tolist(), frames=self.frames),
                )
                self.runner, self.decision = policy.plan(self.packet, self.dest, self.memory, self.bank)
        else:
            cmd = self.runner.cmd
            k = min(self.tick - self.nscan, len(cmd.ref) - 1)
            delta = self.runner.step(k, self.ctrl.odom, state["digits"], rgb, self.lens)
            if rgb is not None:
                name = f"check_{k:04d}.png"
                Image.fromarray(rgb).save(self.packet / name)
                self.gaze.append(dict(sample=k, image=name, delta=delta))
        self.pending = self.ctrl.act(cmd, k)
        self.tick += 1
        token, closed = encode(*self.pending)
        return dict(motion_token=token[None], left_hand_close=closed[:1], right_hand_close=closed[1:])

    def action(self, token, q, dq, gyro, gravity):
        # Chunk converts its transport to float32. Check the whole vector, then apply the
        # corresponding full-precision 29-body + 12-finger setpoint, with no second inference.
        exact = self.pending
        if not np.array_equal(token, encode(*exact)[0]):
            raise ValueError("unexpected target")
        self.pending = None
        return exact, token, None


class Recorder:
    def __init__(self, output):
        self.output = output
        self.steps = 0
        self.events = []

    def append(self, token, hands, raw, decoder_obs, chunk_id, index):
        if chunk_id != self.steps or index != 0:
            raise ValueError("control skipped")
        self.steps += 1


def run(spec, folder, memory, bank, port, *, practice=False):
    loc = spec["locoman"]
    if loc["scene"].startswith("demo_") != practice or "free_translation" in loc:
        raise ValueError("invalid split")
    os.environ["VLM_PORT"] = str(port)
    started = time.monotonic()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "chunks").mkdir()
    w = backend.world(spec)
    device = G1(w)
    lens = device.device.lens()
    packet = folder / "input"
    save(
        packet / "calibration.json",
        dict(K=lens.K.tolist(), mount=lens.mount.tolist(), quat=lens.quat.tolist()),
    )
    controller = Control(lens, loc["instruction"], packet, folder / "plan", memory, bank)
    standard = SimpleNamespace(initial_pose="dataset", fall_height=0.4)
    limit = physics.integer_steps(loc["seconds"], DT, "timeout")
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
    if not log.steps == n == controller.tick == device.control_steps - WARMUP or not 0 < n <= limit:
        raise ValueError("different time base")
    if outcome["physics_steps"] != n * 40 or abs(device.data.time - (warm + n) * DT) > 1e-7:
        raise ValueError("physical clock mismatch")
    device.finish(folder, controller.nscan)
    chk = outcome["criteria"]
    completed = validate_progress(chk)
    decision = controller.decision
    result = jsonable(
        dict(
            **loc,
            **outcome,
            valid_trial=True,
            smoke_test=False,
            timeout_seconds=loc["seconds"],
            mujoco_version=mj.__version__,
            warmup_steps=warm,
            physics_substeps=device.substeps,
            score=chk["normalized_score"],
            completed_atomic_steps=chk["completed_atomic_steps"],
            total_atomic_steps=chk["total_atomic_steps"],
            initial_goal_satisfied=chk.get("initial_goal_satisfied", False),
            initial_progress_score=chk.get("initial_progress_score", 0.0),
            completed=completed,
            normalized_score=chk["normalized_score"],
            route=decision["route"],
            program=decision["program"],
            persistent=bool(getattr(criterion, "persistent_success", False)),
            feet_on_floor_after_warmup=stance["feet_on_floor_after_warmup"],
            settle_seconds=0.4,
            control_dt=DT,
            physics_dt=device.dt,
            exec_steps=1,
        )
    )
    save(folder / "result.json", result)
    if controller.runner is None:
        # A stop during the scan is still the result of this attempt.
        save(
            packet / "observation.json",
            dict(instruction=controller.caption, intrinsic=lens.K.tolist(), frames=controller.frames),
        )
        save(folder / "plan/decision.json", decision)
    save(folder / "phases.json", controller.runner.cmd.phases if controller.runner else {})
    save(folder / "changes.json", controller.runner.changes if controller.runner else [])
    save(folder / "gaze.json", controller.gaze)
    save(folder / "environment.json", spec)
    np.savez_compressed(
        folder / "timing.npz",
        ticks=np.array([e["start_step"] for e in log.events]),
        elapsed=np.array([e["capture_eval_time"] for e in log.events]),
        inference=np.array([e["inference_seconds"] for e in log.events]),
    )
    report = dict(
        elapsed_s=round(time.monotonic() - started, 3),
        duration=n * DT,
        warmup=warm,
        scan=controller.nscan,
        route=decision["route"],
        program=decision["program"],
        training=practice,
        hashes={str(p.relative_to(folder)): checksum(p) for p in sorted(folder.rglob("*")) if p.is_file()},
    )
    save(folder / "complete.part", report)
    (folder / "complete.part").replace(folder / "complete.json")
    return report
