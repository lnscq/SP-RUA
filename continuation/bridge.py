"""Compile suffixes against a measured G1 stance, retaining the committed Sparse5 and O6 prefix."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from s2b.agent import save
from s2b.curves import quat, rot, smooth
from s2b.experience import policy
from s2b.locoman.motion import linpose, wrap
from s2b.model import DT
from s2b.sim import Command
from s2b.subgoal import chain, motion


@dataclass(frozen=True)
class Frame:
    origin: np.ndarray
    yaw: float

    @property
    def R(self):
        return Rotation.from_euler("z", self.yaw)

    @classmethod
    def stance(cls, poses, rest):
        """Infer a planar frame from the midpoint and mean heading of both ankles."""
        forward = rot(poses[4:, 3:]).as_matrix()[:, :2, 0].mean(0)
        if np.linalg.norm(forward) < 0.75 or not np.isfinite(poses).all():
            raise ValueError("inconsistent foot headings")
        yaw = float(np.arctan2(forward[1], forward[0]))
        origin = poses[4:, :3].mean(0) - Rotation.from_euler("z", yaw).apply(rest[4:, :3].mean(0))
        origin[2] = 0.0
        return cls(origin, yaw)

    def local(self, xyz):
        return self.R.inv().apply(np.asarray(xyz) - self.origin)

    def world(self, xyz):
        return self.R.apply(xyz) + self.origin

    def inverse(self):
        return Frame(-self.R.inv().apply(self.origin), -self.yaw)

    def poses(self, poses):
        out = poses.reshape(-1, 7).copy()
        out[:, :3] = self.world(out[:, :3])
        out[:, 3:] = quat(self.R * rot(out[:, 3:]))
        return out.reshape(poses.shape)

    def feature(self, f):
        if isinstance(f, list):
            return [self.feature(item) for item in f]
        out = deepcopy(f)
        for name in ("center", "goal"):
            if f.get(name) is not None:
                out[name] = self.world(f[name]).tolist()
        for name in ("angle", "angle_goal"):
            if f.get(name) is not None:
                out[name] = float(wrap(f[name] + self.yaw))
        if f.get("lip") is not None:
            # A plane coordinate along the outward normal also shifts with translation.
            axis = np.r_[np.cos(out["angle"]), np.sin(out["angle"]), 0.0]
            out["lip"] = float(f["lip"] + self.origin @ axis)
        return out


class LocalScan(chain.Scan):
    """One fixed sensor frame for all three images, including during torso motion."""

    def __init__(self, planner, start, ids, frame):
        super().__init__(planner, start, ids)
        self.frame = frame

    def capture(self, i, odom, lens, rgb):
        if (
            len(self.frames) >= len(self.samples)
            or i not in self.samples
            or i != sorted(self.samples)[len(self.frames)]
        ):
            raise ValueError("out-of-order local observation")
        origin, axes = odom.camera(lens)
        name = f"rgb_{i:04d}.png"
        Image.fromarray(rgb).save(self.dest / name)
        self.frames.append(
            {
                "t": i * DT,
                "origin": self.frame.local(origin).tolist(),
                "axes": (self.frame.R.as_matrix().T @ axes).tolist(),
                "image": name,
            }
        )
        if len(self.frames) == 3:
            save(
                self.dest / "observation.json",
                {
                    "instruction": self.planner.instruction,
                    "intrinsic": lens.K.tolist(),
                    "frames": self.frames,
                },
            )
            save(self.dest / "stance.json", {"xy": self.frame.origin[:2].tolist(), "yaw": self.frame.yaw})


def prefix(cmd, i):
    if not 0 <= i < len(cmd.ref):
        raise ValueError("nonexistent prefix")
    phases = {k: [a, min(b, i * DT)] for k, (a, b) in cmd.phases.items() if round(a / DT) < i}
    return Command(cmd.ref[: i + 1].copy(), cmd.fingers[: i + 1].copy(), cmd.hold[: i + 1].copy(), phases)


def require_support(cmd, i, odom):
    if not motion.stable(cmd, i):
        raise ValueError("reference is in swing")
    measured = np.asarray(odom.poses)
    if (
        not np.isfinite(measured).all()
        or measured[4:, 2].max() > 0.095
        or np.ptp(measured[4:, 2]) > 0.048
        or not 0.43 < measured[0, 2] < 0.96
    ):
        raise ValueError("double support not corroborated by encoders")
    span = np.linalg.norm(measured[4, :2] - measured[5, :2])
    if not 0.09 < span < 0.46:
        raise ValueError("unsupported foot spacing")
    return Frame.stance(measured, odom.w.profile.rest)


def _anchor(ref, feet):
    """Preserve both support targets until each individual foot enters its first swing."""
    for j in range(2):
        foot = ref[:, j + 4]
        old = feet[j]
        dz = foot[:, 2] - foot[0, 2]
        xy = np.linalg.norm(foot[:, :2] - foot[0, :2], axis=1)
        lifted = np.flatnonzero(dz > 0.008)
        if not len(lifted):
            if xy.max() > 0.014:
                raise ValueError("sliding support reference")
            foot[:] = old
            continue
        takeoff = int(lifted[0])
        if xy[:takeoff].max(initial=0) > 0.019:
            raise ValueError("support moved before lift")
        down = np.flatnonzero(dz[takeoff:] < 0.003)
        if not len(down):
            raise ValueError("incomplete swing")
        landing = takeoff + int(down[0])
        if landing - takeoff < 7:
            raise ValueError("swing too short for stance adjustment")
        # The support offset vanishes in the air. Preserve the commanded lift.
        entry = np.flatnonzero(dz[: takeoff + 1] > 1.0e-5)[0]
        blend = 1 - smooth(np.clip((np.arange(landing) - entry) / (landing - entry), 0, 1))
        offset = old[:3] - foot[0, :3]
        turn = (rot(old[3:]) * rot(foot[0, 3:]).inv()).as_rotvec()
        if np.linalg.norm(offset) > 0.14 or np.linalg.norm(turn) > 0.55:
            raise ValueError("new foot placement requires an intermediate step")
        foot[:landing, :3] += blend[:, None] * offset
        foot[:landing, 3:] = quat(Rotation.from_rotvec(blend[:, None] * turn) * rot(foot[:landing, 3:]))
        foot[: entry + 1] = old
        if np.linalg.norm(np.diff(foot[: landing + 1, :3], axis=0), axis=1).max() > 1.30 * DT:
            raise ValueError("retargeted swing exceeds velocity bound")


def align_gait(ref, residual):
    """Apply translational tracking error to the torso and each foot on separate clocks.

    The torso blends through the whole gait. Each foot can absorb its share of
    the correction only while airborne. Pausing the foot clock on the ground
    prevents the support target creeping across a long approach.
    """
    lift = ref[:, 4:, 2] - ref[0, 4:, 2]
    if not np.all(lift.max(axis=0) > 0.008):
        ref[:, :, :2] -= residual[:2]
        return
    walk = np.flatnonzero(lift.max(axis=1) > 0.008)
    if len(walk) < 2:
        raise ValueError("incomplete swing")
    if np.linalg.norm(residual) * 2.25 > 0.22 * DT * (walk[-1] - walk[0]):
        raise ValueError("stance drift too large for this gait")
    decay = 1 - smooth((np.arange(len(ref)) - walk[0]) / (walk[-1] - walk[0]))
    ref[:, :4, :2] -= decay[:, None, None] * residual[None, None, :2]
    for foot in range(2):
        # The integral of the positive height is constant throughout every stance.
        progress = np.maximum(lift[:, foot] - 0.001, 0).cumsum()
        weight = 1 - progress / progress[-1]
        ref[:, 4 + foot, :2] -= weight[:, None] * residual[None, :2]


def duration(start, end, fingers, target):
    distance = np.linalg.norm(end[:, :3] - start[:, :3], axis=1)
    turns = (rot(start[:, 3:]).inv() * rot(end[:, 3:])).magnitude()
    second = max(
        0.32,
        float(np.max(distance / [0.24, 0.36, 0.63, 0.63, 0.55, 0.55])),
        float(np.max(turns) / 2.4),
        float(np.max(np.abs(target - fingers))) / 2.4,
    )
    # The peak derivative of curves.smooth is 2.25 at the midpoint.
    return int(np.ceil(2.25 * second / DT))


def attach(cmd, i, tail, horizon, tag):
    """Append a prepared world-frame motion once, without mutating the old command."""
    tail.check(12)
    if i + len(tail.ref) > horizon:
        raise ValueError(
            f"needs {(len(tail.ref) - 1) * DT:.2f}s, only {(horizon - i - 1) * DT:.2f}s available"
        )
    for field in ("fingers", "hold"):
        if not np.allclose(getattr(cmd, field)[i], getattr(tail, field)[0], rtol=0, atol=1e-10):
            raise ValueError("hand or grip command discontinuity")
    if not np.array_equal(cmd.ref[i], tail.ref[0]):
        raise ValueError("nonidentical pose at splice")
    return chain.segment(prefix(cmd, i), tail, i, tag)


@dataclass
class Transition:
    runner: policy.Runner
    record: dict
    info: dict


def compile_local(cmd, i, odom, runner, record, horizon, tag, *, loaded=False, scan_frame=None):
    """Local skill -> odometry frame. Blend upper body while preserving both support targets.

    Empty-hand transfers only. Carrying a load must use a dedicated load-preserving motion.
    """
    measured = require_support(cmd, i, odom)
    frame = scan_frame or measured
    if np.linalg.norm(measured.origin - frame.origin) > 0.075 or abs(wrap(measured.yaw - frame.yaw)) > 0.19:
        raise ValueError("observation invalidated by change of stance")
    if loaded:
        raise ValueError("cannot reset grip while carrying")
    if runner.anchors:
        raise ValueError("a phase-local skill cannot use a global demonstration clock")
    new = deepcopy(runner)
    suffix = new.cmd
    rest = odom.w.profile.rest
    intended = Frame.stance(cmd.ref[i], rest)
    residual = frame.origin - intended.origin
    if np.linalg.norm(residual) > 0.36 or abs(wrap(frame.yaw - intended.yaw)) > 0.52:
        raise ValueError("stride tracking residual too large")
    # Keep the standing reference around the earlier commanded feet. A walking
    # skill can absorb stance drift while the feet are swinging. Scene estimates
    # used for visual servoing always stay in the measured odometry frame.
    ref = frame.poses(suffix.ref)
    align_gait(ref, residual)
    _anchor(ref, cmd.ref[i, 4:])
    start, end = cmd.ref[i], ref[0].copy()
    old_grip, new_grip = cmd.fingers[i], suffix.fingers[0]
    n = duration(start, end, old_grip, new_grip)
    u = smooth(np.linspace(0, 1, n + 1))
    lead = linpose(start, end, u)
    lead[:, 4:] = start[4:]
    lead[0] = start
    lead[-1] = end
    fingers = old_grip + u[:, None] * (new_grip - old_grip)
    hold = cmd.hold[i] + u * (suffix.hold[0] - cmd.hold[i])
    phases = {
        "align_stance": [0, n * DT],
        **{name: [(n + round(t / DT)) * DT for t in times] for name, times in suffix.phases.items()},
    }
    motion_tail = Command(
        np.concatenate([lead, ref[1:]]),
        np.vstack([fingers, suffix.fingers[1:]]),
        np.r_[hold, suffix.hold[1:]],
        phases,
    )
    new.cmd = attach(cmd, i, motion_tail, horizon, tag)
    shifted = {k + i + n for k in new.looks}
    new.looks.clear()
    new.looks.update(shifted)
    new.last = i
    rec = deepcopy(record)
    if "features" in rec:
        rec["features"] = frame.feature(rec["features"])
    ctrl = new.policy
    if ctrl is not None:
        if hasattr(ctrl, "f"):
            ctrl.f = frame.feature(ctrl.f)
        if getattr(ctrl, "target", None) is not None:
            ctrl.target = frame.world(ctrl.target)
    info = {
        "ticks": len(motion_tail.ref) - 1,
        "bridge_ticks": n,
        "stance_xy": measured.origin[:2].tolist(),
        "yaw": measured.yaw,
        "residual_m": float(np.linalg.norm(residual)),
        "request_start": i,
        "support_locked": True,
    }
    return Transition(new, rec, info)
