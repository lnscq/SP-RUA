"""Simulation device boundary. State access for rendering/stepping stays here."""

import mujoco as mj
import numpy as np

from s2b.g1_o6 import O6Motor
from s2b.model import DT
from s2b.onboard.body import Lens, Sample

from .scene import DATA, profiles
from .vision import Viewer


class SampledServo(O6Motor):
    """One-step velocity prediction for an explicit position servo.

    Only the known rotor and damping model and finger encoders are used.
    tau = kp*(drive-q) - kd*(v + dt*(tau - b*v)/(I+dt*b)).
    The command is passed to the original actuator, with its original
    force guard, without changing the model or the scene integration.
    """

    def __init__(self, world, data):
        super().__init__(world, data)
        dt = world.m.opt.timestep
        inertia = world.m.dof_armature[self.fv] + dt * world.m.dof_damping[self.fv]
        self.factor = inertia / (inertia + dt * self.kd)

    def step(self, data):
        q, v = data.qpos[self.fq], data.qvel[self.fv]
        drive = self.motor.step(q, v)
        raw = self.kp * (drive - q) - self.kd * v
        tau = self.factor * raw + (1 - self.factor) * self.motor.passive_damping * v
        data.ctrl[self.act] = q + (tau.clip(-self.guard, self.guard) + self.kd * v) / self.kp


class SimDevice:
    def __init__(self, world):
        self.w = world
        self.d = world.reset()
        motor = SampledServo if world.m.opt.integrator == mj.mjtIntegrator.mjINT_EULER else world.motor_type
        self.hand = motor(world, self.d)
        self.step = float(world.m.opt.timestep)
        self.count = round(DT / self.step)
        if abs(self.step * self.count - DT) > 1e-10:
            raise ValueError("incompatible control rate")
        self.delta = np.zeros((0, 3))
        self.gyro = self.d.sensor("imu_ang_vel").data

    def sample(self):
        return Sample(
            self.d.qpos[self.w.q].copy(), self.d.qvel[self.w.v].copy(), self.gyro.copy(), self.delta.copy()
        )

    def finger_encoders(self):
        return self.d.qpos[self.w.fq].copy()

    def advance(self, action):
        w, d = self.w, self.d
        body, fingers = action
        d.ctrl[w.body_act] = body
        self.hand.decide(fingers)
        self.delta = np.empty((self.count, 3))
        for k in range(self.count):
            self.hand.step(d)
            mj.mj_step(w.m, d)
            # mj_step leaves pre-integration gyro data. The next gyro sample is
            # the endpoint of this interval in the trapezoidal rule.
            self.delta[k] = self.gyro
        mj.mj_forward(w.m, d)
        self.delta[0] += 0.5 * (self.gyro - self.delta[0])
        self.delta *= self.step

    def lens(self):
        cfg = profiles(DATA)[self.w.scene["locoman"]["key"]]["camera"]
        l = cfg["cameras"]["head_camera_left"]
        if l["parent_body"] != "torso_link" or cfg["image_size"] != [376, 672]:
            raise ValueError("unknown calibration")
        return Lens(
            *(
                np.array(l[key], float)
                for key in ("intrinsic_matrix", "position_in_parent_m", "quaternion_wxyz_in_parent")
            )
        )

    def rgb(self, viewer):
        viewer._set(self.d.qpos)
        viewer.r.update_scene(viewer.d, camera=viewer.eye, scene_option=viewer.opt)
        return viewer.r.render().copy()

    def open_camera(self):
        return Viewer(self.w.scene)
