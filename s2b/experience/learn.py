"""Iterative learning control on a *fixed*, robot-local demonstration, weighted near hand engagement."""

import argparse

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from s2b.agent import save
from s2b.model import ROOT
from s2b.onboard.reflect import read
from s2b.rua.rehearse import HUMAN
from s2b.rua.retarget import build, extract
from s2b.sim import Command

from .practice import execute, load_command, load_signal, parallel
from .resets import TRAIN, ids

PRIOR = ROOT / "results/rua/training/raw"
DEST = TRAIN / "tracking"


def raw(i):
    return build(*extract(HUMAN / f"{i:06d}.npz"))


def rotation(r):
    return Rotation.from_quat(r[..., 3:].reshape(-1, 4), scalar_first=True)


def rot_error(goal, actual):
    return (rotation(goal) * rotation(actual).inv()).as_rotvec().reshape(*goal.shape[:-1], 3)


def palms(poses):
    pairs = poses[:, 2:4]
    rad = np.tile([[0.119, -0.049, 0.0], [0.119, 0.049, 0.0]], (len(poses), 1))
    return pairs[:, :, :3] + rotation(pairs).apply(rad).reshape(-1, 2, 3)


def activity(cmd):
    """Recognize grasp, reach and low work from the demonstrated kinematics only."""
    p = palms(cmd.ref)
    radius = np.linalg.norm(p[:, :, :2] - cmd.ref[:, 0:1, :2], axis=2)
    curl = cmd.fingers.reshape(-1, 2, 6)[:, :, 2:].mean(2)
    close = np.clip((curl - 0.08) / 0.45, 0, 1)
    nearby = maximum_filter1d(close, 81, axis=0, mode="nearest")
    high = np.clip((p[:, :, 2] - 0.65) / 0.17, 0, 1)
    low = np.clip((0.54 - p[:, :, 2]) / 0.15, 0, 1)
    reach = np.clip((radius - 0.30) / 0.19, 0, 1)
    return gaussian_filter1d(np.maximum.reduce([high, low, reach, nearby]), 6, axis=0)


def weighted(x, w):
    return float((x * w).sum() / max(w.sum(), 1e-9))


def metrics(lesson, signal):
    goal = lesson.ref[:-1]
    actual = signal["poses"]
    if goal.shape != actual.shape:
        raise ValueError("ILC requires the original timing")
    w = 0.09 + activity(lesson)[:-1] ** 2
    wrist = np.linalg.norm(goal[:, 2:4, :3] - actual[:, 2:4, :3], axis=2)
    dist = np.linalg.norm(palms(goal) - palms(actual), axis=2)
    ori = np.linalg.norm(rot_error(goal[:, 2:4], actual[:, 2:4]), axis=2)
    foot = np.linalg.norm(goal[:, 4:, :3] - actual[:, 4:, :3], axis=2)
    base = np.linalg.norm(goal[:, 0, :3] - actual[:, 0, :3], axis=1)
    balance = float(np.clip((np.percentile(actual[:, 0, 2], 1) - 0.2) / 0.25, 0, 1))
    score = (
        0.55 * weighted(np.exp(-dist / 0.065), w)
        + 0.13 * weighted(np.exp(-ori / 0.50), w)
        + 0.16 * np.exp(-foot / 0.09).mean()
        + 0.16 * np.exp(-base / 0.12).mean()
    )
    return dict(
        fit=float(score * balance),
        balance=balance,
        palm_m=weighted(dist, w),
        wrist_m=weighted(wrist, w),
        angle_rad=weighted(ori, w),
        foot_m=float(foot.mean()),
        pelvis_m=float(base.mean()),
        wrist_p75_m=float(np.percentile(wrist, 75)),
        palm_p75_m=float(np.percentile(dist, 75)),
    )


def limit(x, cap):
    return x * np.minimum(
        1.0, np.asarray(cap) / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-9)
    )


def nudge(goal, prev, signal, step=1.0):
    """Filter observed tracking residuals, compensate latency, clip accumulated offsets in SE(3)."""
    actual = signal["poses"]
    if not np.allclose(signal["reference"], prev.ref[:-1], atol=1.0e-8):
        raise ValueError("mismatch between command and experience")
    ref = goal.ref
    n = len(ref)
    act = activity(goal)[:, :, None]
    ramp = np.clip(np.arange(n) / 38, 0, 1)[:, None, None]
    lead = np.minimum(np.arange(n) + 3, n - 2)

    def filt(x, sigma=4.3):
        return gaussian_filter1d(x, sigma, axis=0, mode="nearest")[lead]

    dp = filt(ref[:-1, :, :3] - actual[:, :, :3])
    dr = filt(rot_error(ref[:-1], actual), 5)
    # A small common translation preserves relative root/ankle geometry on approach.
    common = limit(filt(ref[:-1, 0:1, :3] - actual[:, 0:1, :3], 9), 0.10)
    common[:, :, 2] *= 0.2
    update = np.zeros_like(dp)
    update[:, :2] = 0.29 * common + 0.10 * limit(dp[:, :2], 0.11)
    update[:, 4:] = 0.25 * common + 0.14 * limit(dp[:, 4:], 0.14)
    update[:, 4:, 2] = np.clip(0.29 * dp[:, 4:, 2], -0.014, 0.019) * np.clip(
        (ref[:, 4:, 2] - 0.037) / 0.04, 0, 1
    )
    update[:, 2:4] = limit(dp[:, 2:4] * (0.53 + 0.17 * act), 0.075)
    # Orientation offset is applied in the local startup frame, independently for each arm.
    dq = np.zeros_like(dr)
    dq[:, :2] = limit(0.25 * dr[:, :2], 0.06)
    dq[:, 4:, 2] = np.clip(0.23 * dr[:, 4:, 2], -0.05, 0.05)
    dq[:, 2:4] = limit((0.30 + 0.15 * act) * dr[:, 2:4], 0.21)
    offsets = (prev.ref[:, :, :3] - ref[:, :, :3]) * 0.975 + step * ramp * update
    delta = 0.965 * rot_error(prev.ref, ref) + step * ramp * dq
    xyz = limit(offsets, np.array([0.13, 0.13, 0.21, 0.21, 0.14, 0.14])[None, :, None])
    r = limit(delta, np.array([0.15, 0.16, 0.52, 0.52, 0.17, 0.17])[None, :, None])
    next_ref = ref.copy()
    next_ref[:, :, :3] += xyz
    next_ref[:, :, 3:] = (
        (Rotation.from_rotvec(r.reshape(-1, 3)) * rotation(ref)).as_quat(scalar_first=True).reshape(n, 6, 4)
    )
    cmd = Command(next_ref, goal.fingers.copy(), goal.hold.copy(), goal.phases.copy())
    cmd.check(12)
    return cmd


def refine(i, rounds):
    goal = raw(i)
    history = []
    best = None
    chosen = prior = None
    stale = 0
    for k in range(1 + rounds):
        folder = DEST / f"{i:06d}" / f"{k:02d}"
        if k == 0:
            cmd = goal
            signal = load_signal(PRIOR / f"{i:06d}")
            assert np.allclose(signal["reference"], cmd.ref[:-1])
        else:
            step = [1.0, 0.67, 0.41, 0.25][min(stale, 3)]
            cmd = nudge(goal, chosen, prior, step)
            if (folder / "experience.json").is_file():
                stored = load_command(folder)
                assert np.array_equal(cmd.ref, stored.ref)
                signal = load_signal(folder)
            else:
                signal = execute(i, cmd, folder)
        rec = dict(episode=i, round=k, parent=best["round"] if best else None, **metrics(goal, signal))
        if k > 0:
            rec["step"] = step
            save(folder / "experience.json", rec)
        history.append(rec)
        if best is None or rec["fit"] > best["fit"]:
            best, chosen, prior, stale = rec, cmd, signal, 0
        else:
            stale += 1
    info = dict(episode=i, history=history, best=best["round"])
    save(DEST / f"{i:06d}/progress.json", info)
    return i, best["round"], round(history[0]["palm_m"], 4), round(best["palm_m"], 4)


def report(samples):
    rows = [read(DEST / f"{i:06d}/progress.json") for i in samples]
    for j in [*range(len(rows[0]["history"])), "best"]:
        data = [row["history"][row["best"] if j == "best" else j] for row in rows]
        print(
            j,
            {
                name: round(float(np.median([row[name] for row in data])), 5)
                for name in ["fit", "palm_m", "angle_rad", "foot_m", "pelvis_m", "wrist_p75_m"]
            },
            flush=True,
        )
    save(DEST / "summary.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--only", type=int, nargs="+")
    a = p.parse_args()
    samples = a.only or ids("train")
    assert set(samples).issubset(ids("train"))
    parallel(refine, [(i, a.rounds) for i in samples], a.workers)
    report(samples)
