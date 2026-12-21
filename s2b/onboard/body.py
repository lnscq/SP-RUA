"""Only the robot description and local sensor samples enter this controller."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from s2b.locoman.motion import Path
from s2b.model import DT, World
from s2b.policy import Policy, window


def robot():
    return World(dict(robot="g1_o6", tracker="g1_o6_grip"))


@dataclass(frozen=True, slots=True)
class Sample:
    joint: np.ndarray
    rate: np.ndarray
    gyro: np.ndarray
    # Time-ordered body-frame angular increments since the last control tick.
    delta: np.ndarray


@dataclass(frozen=True, slots=True)
class Lens:
    K: np.ndarray
    mount: np.ndarray
    quat: np.ndarray


def sweep():
    """Fixed movement for active stereo. These frames are part of the episode."""
    p = Path(robot())
    for name, sign, sec in [("left", -1, 0.88), ("right", 1, 1.22), ("center", 0, 0.88)]:
        p.pose("look_" + name, sec, body=[0, 0.016 * sign, 0, 0, 0, 13 * sign])
        p.wait("rest_" + name, 0.24)
    cmd = p.finish()
    times = (0, *(round(cmd.phases["rest_" + k][1] / DT) for k in ("left", "right")))
    return cmd, times


class Odometry:
    """Flat-ground leg odometry. No base position, orientation or contact input.

    Start in a double-support stance with level feet. Integrate body gyro and
    estimate displacement by the relative motion of low sole points. Estimate
    height from foot kinematics. A foot sliding on the floor can introduce drift.
    """

    def __init__(self, body):
        self.w = body
        self.fk = body.reset()
        self.rotation = Rotation.identity()
        self.pos = np.zeros(3)
        self.last = None
        self.heel = np.array(
            [[x, y, -body.profile.rest[-1, 2]] for x in (-0.049, 0.04, 0.129) for y in (-0.022, 0.022)]
        )

    def update(self, sample):
        b, d = self.w, self.fk
        if sample.joint.shape != (len(b.q),) or sample.rate.shape != (len(b.q),):
            raise ValueError("body encoders must be in deployment order")
        if sample.gyro.shape != (3,) or sample.delta.shape[1:] != (3,) or sample.delta.ndim != 2:
            raise ValueError("bad inertial sample")
        if any(not np.isfinite(x).all() for x in (sample.joint, sample.rate, sample.gyro, sample.delta)):
            raise ValueError("invalid local sensors")
        turns = sample.delta
        if len(turns):
            # Second-order composition for all IMU samples within one control tick.
            coning = np.cross(np.cumsum(turns, axis=0), turns).sum(0)
            self.rotation = self.rotation * Rotation.from_rotvec(turns.sum(0) + 0.5 * coning)
        d.qpos[:3] = 0
        d.qpos[3:7] = self.rotation.as_quat(scalar_first=True)
        d.qpos[b.q] = sample.joint
        d.qvel[b.v] = sample.rate
        d.qvel[3:6] = sample.gyro
        mj.mj_kinematics(b.m, d)
        feet = b.kp[4:]
        soles = (d.xpos[feet, None] + self.heel @ d.xmat[feet].reshape(-1, 3, 3).transpose(0, 2, 1)).reshape(
            -1, 3
        )
        if self.last is not None:
            z = 0.5 * (soles[:, 2] + self.last[:, 2])
            weights = np.exp(-(z - z.min()) / 0.0025)
            self.pos[:2] += np.average(self.last[:, :2] - soles[:, :2], axis=0, weights=weights)
        self.last = soles
        self.pos[2] = -soles[:, 2].min()
        self.poses = b.poses(d)
        self.poses[:, :3] += self.pos

    def camera(self, calibration):
        torso = self.poses[1]
        rotation = Rotation.from_quat(torso[3:], scalar_first=True)
        xyz = torso[:3] + rotation.apply(calibration.mount)
        camera = rotation * Rotation.from_quat(calibration.quat, scalar_first=True)
        # Optical axes for OpenCV. x right, y down, z forward.
        return xyz, camera.as_matrix() @ np.diag([1.0, -1.0, -1.0])


class Tracker:
    """Feed a robot-only FK cache, never the scene's mjData, to Sparse5."""

    def __init__(self):
        body = robot()
        self.odom = Odometry(body)
        self.policy = Policy(body)

    def act(self, cmd, t):
        k = min(t, len(cmd.ref) - 1)
        ref = window(cmd.ref, k, self.odom.pos[:2])
        b, d = self.odom.w, self.odom.fk
        self.policy.act(d, ref, float(cmd.hold[k]))
        return d.ctrl[b.body_act].copy(), cmd.fingers[k].copy()


def standby(body):
    from s2b.sim import Command

    return Command(np.tile(body.profile.rest[None], (2, 1, 1)), np.zeros((2, 12)), np.zeros(2))
