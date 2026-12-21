"""Generate FK-only G1 hold, bend, reach and return motions, mixed with retargeted LAFAN1."""

import argparse
from pathlib import Path
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/g1"


def arm(rng, forward, spread, waist, roll, yaw, noise):
    # Sample smooth correlated shoulder-elbow-wrist motion, with the hands roughly level.
    pitch = forward + rng.normal(0, noise)
    elbow = roll - pitch - waist + rng.normal(0, noise)
    ab = spread + rng.normal(0, noise)
    az = yaw + rng.normal(0, noise)
    return [
        pitch,
        ab,
        az,
        elbow,
        -ab + rng.normal(0, noise * 1.8),
        -roll + rng.normal(0.06, noise * 2),
        -az - 0.12 + rng.normal(0, noise * 1.8),
    ]


def generate(rng, model, d, idx):
    u = rng.uniform
    r = 0 if idx % 4 else u(-0.095, 0.13)

    def posture(knee, lean, waist, arms, twist=0):
        hip = -0.5 * knee + lean
        left = [hip, r, 0.0, knee, -knee - hip, -r]
        right = [hip, -r, 0.0, knee, -knee - hip, r]
        return np.array(left + right + [twist, 0.0, waist] + arms[0] + arms[1])

    def pair(p, s, w, v, y, noise):
        a = arm(rng, p, s, w, v, y, noise)
        b = arm(rng, p, s, w, v, y, noise)
        for j in (1, 2, 4, 6):
            b[j] *= -1
        return [a, b]

    q0 = posture(0.669, 0.0225, 0.0, [[0.2, s * 0.2, 0.0, 0.6, 0.0, 0.0, 0.0] for s in [1, -1]])
    variation = idx % 7 == 0
    w = u(0.01, 0.36)
    k = u(0.70, 1.53)
    f = u(-0.55, 0.03)
    y = u(-0.4, -0.02)
    ab = u(0.16, 0.44)
    pitch = u(0.28, 0.90)
    noise = 0.16 if variation else u(0.025, 0.078)
    lean = u(-0.04, 0.058)
    twist = u(-0.30, 0.30) if variation else u(-0.065, 0.065)
    q1 = posture(k, lean, w, pair(f, ab + 0.18, w, pitch, y + 0.12, noise), twist)
    q2 = posture(k, lean, w, pair(f, ab, w, pitch, y, noise), twist)
    w2 = u(-0.10, 0.19)
    q3 = posture(
        u(0.30, 0.78),
        u(-0.03, 0.056),
        w2,
        pair(f - u(0.05, 0.42), ab, w2, pitch - u(0.35, 0.8), y, noise),
        -twist * 0.35,
    )
    if idx % 5 == 1:
        q1 = q2.copy()
    if idx % 16 == 2:
        q0 = q3.copy()
    qs = []
    for a, b, travel, hold in [
        (q0, q0, 0, 30),
        (q0, q1, 45, 15),
        (q1, q2, 24, 40),
        (q2, q3, 54, 52),
        (q3, q1, 57, 18),
        (q1, q0, 45, 20),
    ]:
        t = np.arange(1, travel + 1) / max(1, travel)
        blend = t**3 * (10 - 15 * t + 6 * t * t)
        qs.append(a + (b - a) * np.r_[blend, np.ones(hold)][:, None])
    qs = np.vstack(qs).clip(model.jnt_range[1:, 0] + 0.015, model.jnt_range[1:, 1] - 0.015)
    # Translate the free base so the ankle roll links sit at the foot capsule height.
    rows = np.zeros((len(qs), 36))
    rows[:, 6] = 1.0
    rows[:, 7:] = qs
    foot = model.body("left_ankle_roll_link").id
    d.qpos[:3] = 0
    for i, q in enumerate(qs):
        d.qpos[7:] = q
        mj.mj_kinematics(model, d)
        rows[i, 0] = -d.xpos[foot, 0]
        rows[i, 2] = 0.035 - d.xpos[foot, 2]
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=480)
    p.add_argument("--seed", type=int, default=5701)
    args = p.parse_args()
    out = DATA / "mix"
    out.mkdir(parents=True, exist_ok=True)
    src = sorted((DATA / "lafan").glob("*.csv"))
    assert len(src) == 40
    for f in src:
        dest = out / f.name
        if not dest.exists():
            dest.symlink_to(Path("../lafan") / f.name)
        assert dest.resolve() == f.resolve()
    m = mj.MjModel.from_xml_path(str(ROOT / "vendor/mjlab_g1/xmls/g1.xml"))
    d = mj.MjData(m)
    rng = np.random.default_rng(args.seed)
    frames = 0
    for i in range(args.count):
        rows = generate(rng, m, d, i)
        np.savetxt(out / f"synth_{i:04d}.csv", rows, delimiter=",", fmt="%.7f")
        frames += len(rows)
    print(f"{len(src)} LAFAN1 clips, {args.count} synthetic, {frames} synthetic frames at 30 Hz")
