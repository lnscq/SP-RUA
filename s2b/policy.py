"""DeploySparse5 inference and Eq. (2) reference feedback for either body."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from .model import DEPLOY, DT

OFFSETS = np.arange(-1, 10)


@lru_cache(maxsize=4)
def session(path=DEPLOY, version=None):
    # The version argument invalidates a cached session after replacing a checkpoint.
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path.with_name(cfg["model_path"])), options, providers=["CPUExecutionProvider"]
    ), cfg


def window(ref, i, actual_xy, gain=1.6, vmax=0.38):
    w = ref[(i + OFFSETS).clip(0, len(ref) - 1)]
    v = gain * (ref[i, 0, :2] - actual_xy)
    v *= min(1.0, vmax / max(np.linalg.norm(v), 1e-12))
    # k refers to the relative time, not the array index (offsets start at -1).
    w[:, :, :2] += (DT * OFFSETS.clip(0))[:, None, None] * v
    return w


class Policy:
    """Only a frozen ONNX policy sets the body actuator targets."""

    def __init__(self, world):
        self.world = world
        path = world.deploy
        self.net, cfg = session(
            path, (path.stat().st_mtime_ns, path.with_suffix(".onnx").stat().st_mtime_ns)
        )
        self.j = len(world.joints)
        self.p = 3 * self.j + 6
        if (
            cfg["interface"]["name"] != "sparse5"
            or tuple(cfg["policy_joint_names"]) != world.joints
            or tuple(cfg["motion"]["body_names"]) != world.keypoints
            or not np.array_equal(cfg["motion"]["future_steps"], OFFSETS)
        ):
            raise ValueError(f"{path} has incompatible joint order or keypoint interface")
        for name, expected in (("action_scale", world.scale), ("default_joint_pos", world.rest)):
            if not np.allclose([cfg[name][j] for j in world.joints], expected, atol=1e-8):
                raise ValueError(f"{path} has incompatible {name}")
        shapes = {x.name: x.shape for x in self.net.get_inputs()}
        self.has_hold = "hold" in shapes
        expected = {"proprio": [10 * self.p], "root_quat_hist": [80], "ref_kp": [462]}
        if self.has_hold:
            expected["hold"] = [10]
        if shapes != expected:
            raise ValueError(f"expected {expected}, received {shapes}")
        self.history = np.empty((10, self.p + 9), dtype=np.float32)
        self.previous = np.zeros(self.j, dtype=np.float32)
        self.first = True

    def act(self, data, ref, hold):
        w, j, p = self.world, self.j, self.p
        self.history[:-1] = self.history[1:]
        row = self.history[-1]
        row[:j] = data.qpos[w.q] - w.rest
        row[j : 2 * j] = data.qvel[w.v]
        row[2 * j : 2 * j + 3] = data.qvel[3:6]
        row[2 * j + 3 : 2 * j + 6] = -data.xmat[w.kp[0], 6:]
        row[2 * j + 6 : p] = self.previous
        row[p : p + 4] = data.qpos[3:7]
        row[p + 4 : p + 8] = ref[0, 0, 3:]
        row[p + 8] = hold
        if self.first:
            self.history[:] = row
            self.first = False
        inputs = dict(
            proprio=self.history[:, :p].ravel(),
            root_quat_hist=self.history[:, p : p + 8].ravel(),
            ref_kp=ref.ravel().astype(np.float32),
        )
        if self.has_hold:
            inputs["hold"] = self.history[:, p + 8].copy()
            self.previous, load = self.net.run(["action", "load_est"], inputs)
        else:
            (self.previous,) = self.net.run(["action"], inputs)
            load = np.zeros(3)
        if not np.isfinite(self.previous).all():
            raise FloatingPointError("nonfinite policy action")
        data.ctrl[w.body_act] = w.rest + self.previous * w.scale
        return load
