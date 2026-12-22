"""Score a complete transfer with the encoder history and two stills after the hand leaves."""

import argparse
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from s2b.agent import save
from s2b.onboard.vision import bearing, project

from .coupling import active_hand, at
from .outcomes import Shots, clip
from .practice import load_command, load_signal, parallel
from .resets import TRAIN


@lru_cache(48)
def descriptor(path, box):
    image = cv2.imread(str(path))
    x, y, r, t = np.rint(box).astype(int)
    patch = image[max(0, y) : t, max(0, x) : r]
    if patch.size < 40:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(float).reshape(-1, 3)
    bright = hsv[(hsv[:, 2] > 45) & (hsv[:, 1] > np.percentile(hsv[:, 1], 62))]
    if len(bright) < 12:
        return None
    freq = np.bincount(bright[:, 0].astype(int), minlength=180)
    code = int(np.argmax(sum(np.roll(freq, i) for i in range(-3, 4))))
    chosen = bright[np.abs((bright[:, 0] - code + 90) % 180 - 90) < 8]
    if len(chosen) < 8:
        return None
    s, v = np.median(chosen[:, 1:], 0)
    return (code, float(s), float(v))


def signature(bgr, K, origin, axes, f, desc):
    if not desc or desc[1] < 55:
        return None
    hue, sat, val = desc
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    mask = (
        (abs((hsv[:, :, 0] - hue + 90) % 180 - 90) < 7)
        & (hsv[:, :, 1] > sat * 0.58)
        & (hsv[:, :, 2] > val * 0.39)
    )
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    goal = np.array(f["goal"]) + [0, 0, 0.5 * f["height"]]
    projected = project(np.stack([goal - [0, 0, 0.055], goal + [0, 0, 0.055]]), K, origin, axes)
    vertical = projected[1] - projected[0]
    vertical /= max(np.linalg.norm(vertical), 1.0e-4)
    lateral = np.array([vertical[1], -vertical[0]])
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for j in np.flatnonzero((stats[:, 4] >= 23) & (stats[:, 4] < 17000)):
        if j == 0:
            continue
        ray = bearing(centers[j], K, axes)[0]
        if abs(ray[2]) < 0.025:
            continue
        loc = origin + ray * ((goal[2] - origin[2]) / ray[2])
        dist = float(np.linalg.norm(loc - goal))
        if dist > 0.325:
            continue
        extent = np.argwhere(labels == j)[:, ::-1]
        v = np.ptp(extent @ vertical)
        w = np.ptp(extent @ lateral)
        if v < 3 or w < 3:
            continue
        full = np.linalg.norm(projected[0] - projected[1]) * f["height"] / 0.11
        quality = np.exp(-dist / 0.18) * min(1.0, stats[j, 4] / 180)
        if best is None or quality > best["quality"]:
            best = dict(
                quality=float(quality),
                dist=dist,
                center=loc.tolist(),
                aspect=float(v / w),
                upright=clip((v / w - 0.81) / 0.54) * clip((v / max(full, 1.0) - 0.42) / 0.37),
            )
    return best


def evaluate(folder, variation=0):
    from .shifts import folder as source

    shots = Shots(folder)
    f = shots.f
    cmd = load_command(folder)
    h = active_hand(cmd)
    data = load_signal(folder)
    wrist = data["poses"][:, 2 + h]
    rot = R.from_quat(wrist[:, 3:], scalar_first=True)
    center = wrist[:, :3] + rot.apply([0.14, 0.052 * (1 if h == 1 else -1), 0.013])
    close = at(cmd, "grasp")
    end = at(cmd, "release")
    where = np.flatnonzero(data["requests"][close:, 6 * h + 2] < 0.6)
    release = (close + where[0]) if len(where) else end
    carried = np.median(center[release : release + 8], 0)
    # Approximate attitude from the change in wrist orientation, not the simulator's object pose.
    upright = (rot[release] * rot[close].inv()).apply([0, 0, 1.0])
    tilt = float(np.arccos(np.clip(upright[2], -1.0, 1.0)))
    gap = float(carried[2] - f["goal"][2] - f["height"] * 0.5)
    error = float(np.linalg.norm(carried[:2] - np.array(f["goal"][:2])))
    distance = float(np.exp(-max(error - 0.025, 0) / 0.103))
    enc = data["fingers"][end - 12 : end, 6 * h : 6 * h + 6]
    opened = clip(1.0 - np.median(enc[:, 2:]) / 0.32)
    retention = shots.meta["held"]
    typ = shots.meta["group"]
    result = dict(error=error, release_tick=int(release), gap_z=gap, tilt=tilt, opened=opened)
    if typ in ("lower", "raise"):
        desc = descriptor(source(shots.meta["episode"], variation) / "input/rgb_0000.png", tuple(f["box"]))
        images = [
            signature(img, shots.K, o, a, f, desc)
            for img, o, a in (shots.view("observe"), shots.view(max(shots.frames)))
        ]
        result.update(images=images)
        # Blind views remain unverified and receive no image bonus.
        visual = 0.0
        if all(images):
            drift = float(np.linalg.norm(np.subtract(*[im["center"] for im in images])))
            fixed = float(np.exp(-max(0.0, drift - 0.006) / 0.042))
            nearby = float(np.exp(-max(0.0, images[-1]["dist"] - 0.065) / 0.09))
            visual = (0.45 + 0.55 * images[-1]["upright"]) * fixed * nearby
            result.update(drift=drift, visual=visual)
        pose = distance * np.exp(-max(abs(gap - 0.012) - 0.014, 0) / 0.048) * np.exp(-tilt / 0.6)
        reward = retention * (0.28 + 0.24 * pose + 0.38 * visual + 0.1 * opened)
    else:
        pose = np.exp(-max(0.0, tilt - 0.26) / 0.78)
        reward = retention * (0.22 + 0.62 * distance + 0.09 * pose + 0.07 * opened)
    return dict(**shots.meta, deposit=result, reward=float(reward))


def measure(root, workers):
    files = sorted(root.glob("*/*/experience.json"))
    trials = parallel(evaluate, [(p.parent,) for p in files], workers)
    save(root / "deposits.json", trials)
    return trials


def stats(trials):
    from .transfers import rankings

    for group, rows in rankings(trials).items():
        sample = [r for r in trials if r["group"] == group]
        print(
            group,
            len(sample),
            "seen",
            sum("visual" in r["deposit"] for r in sample),
            "upright",
            sum(r["deposit"].get("visual", 0) > 0.67 for r in sample),
            [(r["candidate"], r["grips"], round(r["quality"], 3)) for r in rows[:5]],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", default=["hold", "transport", "landing", "uncage", "delayed"])
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    for g in a.groups:
        print(g, flush=True)
        stats(measure(TRAIN / g, a.workers))
