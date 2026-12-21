"""Turn human robot motion into local sparse targets and compliant O6 synergies."""

from functools import lru_cache

import cv2
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from s2b.curves import smooth
from s2b.locoman.motion import linpose
from s2b.model import DT
from s2b.onboard.body import robot
from s2b.sim import Command

cv2.setNumThreads(1)


@lru_cache(1)
def anatomy():
    return robot()


def o6(angles, indices):
    # A human Dexterous 3-1 hand has one opposed thumb and two long digits.
    # Map flexion by absolute bend, mirrored across the two hands.
    joint = angles[:, indices]
    fingers = np.abs(joint[:, 3:7]).reshape(-1, 2, 2)
    curl = np.clip((0.6 * fingers[:, :, 0] + 0.4 * fingers[:, :, 1]) / 1.1, 0.0, 1.0)
    thumb = np.clip((np.abs(joint[:, 2]) + 0.45 * np.abs(joint[:, 1])) / 1.38, 0.0, 1.0)
    force = np.maximum(thumb, curl.mean(1))
    contact = np.maximum.accumulate(force[::-1])[::-1] > 0.35
    effort = np.maximum(gaussian_filter1d(force, 10), force)
    opposition = np.where(contact, 1.19, 1.19 * effort)
    return np.column_stack(
        (0.46 * force, opposition, 1.23 * curl[:, 1], 1.23 * curl[:, 0], 1.15 * curl[:, 0], 1.07 * curl[:, 0])
    )


def extract(path):
    w = anatomy()
    d = w.reset()
    with np.load(path, allow_pickle=False) as record:
        names = record["joints"].tolist()
        angles = record["angles"]
        roots = record["root"]
    if len(names) != 43 or roots.shape != (len(angles), 7):
        raise ValueError("invalid human motion")
    selected = [names.index(key) for key in w.joints]
    palms = []
    for side in ("left", "right"):
        ids = [
            names.index(f"{side}_hand_{part}_joint")
            for part in ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
        ]
        palms.append(o6(angles, ids))
    hands = np.hstack(palms)
    # Strip absolute heading and translation. For all action synthesis the
    # origin is simply the robot's starting point, x forward and y left.
    yaw = Rotation.from_quat(roots[0, 3:], scalar_first=True).as_euler("xyz")[2]
    basis = Rotation.from_euler("z", -yaw)
    pos = basis.apply(roots[:, :3] - np.r_[roots[0, :2], 0.0])
    q = (basis * Rotation.from_quat(roots[:, 3:], scalar_first=True)).as_quat(scalar_first=True)
    poses = np.empty((len(roots), 6, 7))
    for i in range(len(roots)):
        d.qpos[:3] = pos[i]
        d.qpos[3:7] = q[i]
        d.qpos[w.q] = angles[i, selected]
        mj.mj_kinematics(w.m, d)
        poses[i] = w.poses(d)
    return poses, hands


def resample(x, n):
    idx = np.linspace(0, len(x) - 1, num=n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(x) - 1)
    fract = (idx - lo).reshape((-1,) + (1,) * (x.ndim - 1))
    return x[lo] + fract * (x[hi] - x[lo])


def build(poses, hands, tempo=1.0, reach=0.0, grip=1.0, drop=0.0, lateral=0.0):
    w = anatomy()
    ref = poses.copy()
    # Keep signs continuous before low-pass filtering unit quaternion series.
    qq = ref[:, :, 3:]
    qq[1:] *= np.cumprod(np.where((qq[:-1] * qq[1:]).sum(2) < 0, -1.0, 1.0), axis=0)[:, :, None]
    ref = gaussian_filter1d(ref, 1.0, axis=0, mode="nearest")
    fk = ref[:, 2:4, :3] - ref[:, 0:1, :3]
    reach_factor = np.clip((np.linalg.norm(fk[:, :, :2], axis=2) - 0.21) / 0.31, 0, 1)
    ref[:, 2:4, 0] += reach_factor * reach
    ref[:, 2:4, 1] += reach_factor * lateral * np.array([1, -1])
    ref[:, 2:4, 2] += reach_factor * drop
    n = max(5, round(len(ref) * tempo))
    ref = resample(ref, n)
    ref[:, :, 3:] /= np.linalg.norm(ref[:, :, 3:], axis=-1, keepdims=True)
    hands = gaussian_filter1d(resample(hands, n), 1.45, axis=0)
    hands[:, [0, 2, 3, 4, 5, 6, 8, 9, 10, 11]] *= grip
    hands = np.minimum(hands, w.profile.finger_hi)
    # Smoothly reconcile the two neutral stances without changing joint states.
    offset = np.linalg.norm(ref[0, :, :3] - w.profile.rest[:, :3], axis=1).max()
    steps = round(np.clip(0.4 + 1.4 * offset, 0.55, 1.65) / DT)
    u = smooth(np.arange(steps) / steps)
    enter = linpose(w.profile.rest, ref[0], u)
    all_ref = np.concatenate((enter, ref))
    all_ref[1:, :, 3:] *= np.cumprod(
        np.where(np.sum(all_ref[1:, :, 3:] * all_ref[:-1, :, 3:], axis=2) < 0, -1.0, 1.0), axis=0
    )[:, :, None]
    targets = np.vstack((hands[0] * u[:, None], hands))
    command = Command(
        all_ref,
        targets,
        np.zeros(len(all_ref)),
        dict(prepare=[0, steps * DT], imitate=[steps * DT, (len(all_ref) - 1) * DT]),
    )
    command.check(12)
    return command


def descriptor(rgb):
    small = cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    luma = small.mean(2)
    edges = cv2.Laplacian(luma, cv2.CV_32F, ksize=3)
    return np.concatenate((small.ravel() / 255, np.clip(edges / 512, -1, 1).ravel()))


def nearest(instruction, rgb, bank):
    ids = [i for i, record in enumerate(bank["skills"]) if instruction == record["instruction"]]
    if not ids:
        raise ValueError("no demonstration for this instruction")
    visually = descriptor(rgb)

    def distance(index):
        row = bank["skills"][index]
        mismatch = float(np.mean((bank["descriptors"][index] - visually) ** 2) ** 0.5)
        return mismatch + 0.17 * (1 - row["confidence"])

    i = min(ids, key=distance)
    return i, float(distance(i))
