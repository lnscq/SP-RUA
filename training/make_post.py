"""Extra stance and hip hinge examples for O6 post-training, with no object demo."""

from pathlib import Path
import numpy as np
import mujoco as mj
from make_mix import ROOT, DATA, generate


def ease(u):
    t = np.clip(u, 0, 1)
    return t * t * t * (10 + t * (6 * t - 15))


def plant(m, d, rows, foot):
    idx = m.body(foot + "_ankle_roll_link").id
    d.qpos[:3] = 0
    for i, row in enumerate(rows):
        d.qpos[3:7] = np.roll(row[3:7], 1)
        d.qpos[7:] = row[7:]
        mj.mj_kinematics(m, d)
        rows[i, 0] = -d.xpos[idx, 0]
        rows[i, 1] = (0.1185 if foot == "left" else -0.1185) - d.xpos[idx, 1]
        rows[i, 2] = 0.035 - d.xpos[idx, 2]
    return rows


def hinge(rng, m, d, i):
    # Correlated joint priors only. The sampled six-point edits are applied by
    # training/edited.py, independently of the dense q targets.
    rows = generate(rng, m, d, i)
    t = np.arange(len(rows))
    u = ease((t - 30) / 45) - ease((t - 154) / 54) + ease((t - 260) / 57) - ease((t - 335) / 45)
    angle = rng.uniform(0.10, 0.52) * u
    q = rows[:, 7:]
    q[:, [0, 6]] -= angle[:, None]
    old = q[:, 14].copy()
    q[:, 14] = q[:, 14] * (1 - u) + u * rng.uniform(-0.06, 0.13)
    delta = q[:, 14] + angle - old
    q[:, [15, 22]] -= (0.5 * delta)[:, None]
    q[:, [18, 25]] -= (0.5 * delta)[:, None]
    # Include both the compact and splayed neutral arm poses.
    arm = rng.uniform(-0.055, 0.18)
    q[:, 16] += arm * (1 - u)
    q[:, 23] -= arm * (1 - u)
    q[:, 21] -= rng.uniform(0, 0.32) * u
    q[:, 28] += rng.uniform(0, 0.32) * u
    np.clip(q, m.jnt_range[1:, 0] + 0.01, m.jnt_range[1:, 1] - 0.01, out=q)
    rows[:, 4] = np.sin(angle / 2)
    rows[:, 6] = np.cos(angle / 2)
    return plant(m, d, rows, "left")


def single(rng, m, d, side):
    # Shift over the stance leg, flex the free hip/knee and return.
    n = 330
    rows = np.zeros((n, 36))
    t = np.arange(n)
    rows[:, 6] = 1.0
    q = rows[:, 7:]
    shift = ease((t - 25) / 65) - ease((t - 248) / 65)
    up = ease((t - 90) / 46) - ease((t - 198) / 46)
    roll = -side * rng.uniform(0.16, 0.215) * shift
    depth = rng.uniform(0.2, 0.95)
    for j, s in enumerate([1, -1]):
        swing = up * depth if s != side else np.zeros(n)
        leg = 6 * j
        q[:, leg + 0] = -0.312 - 0.63 * swing
        q[:, leg + 1] = roll + 0.025 * s * swing
        q[:, leg + 3] = 0.669 + swing
        q[:, leg + 4] = -0.357 - 0.37 * swing
        q[:, leg + 5] = -roll
        a = 15 + 7 * j
        q[:, a] = 0.2 - 0.35 * shift
        q[:, a + 1] = s * (0.28 + rng.uniform(0.22, 0.72) * shift)
        q[:, a + 3] = 0.6 - 0.4 * shift
    return plant(m, d, rows, "left" if side == 1 else "right")


def main():
    out = DATA / "post"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((DATA / "mix").glob("*.csv"))
    assert len(files) == 520
    for f in files:
        link = out / f.name
        if not link.exists():
            link.symlink_to(Path("../mix") / f.name)
    m = mj.MjModel.from_xml_path(str(ROOT / "vendor/mjlab_g1/xmls/g1.xml"))
    d = mj.MjData(m)
    rng = np.random.default_rng(5713)
    for i in range(400):
        np.savetxt(out / f"bend_{i:04d}.csv", hinge(rng, m, d, i), delimiter=",", fmt="%.7f")
    for i in range(80):
        np.savetxt(
            out / f"balance_{i:04d}.csv",
            single(rng, m, d, 1 if i % 2 else -1),
            delimiter=",",
            fmt="%.7f",
        )
    print(
        f"{len(list(out.glob('*.csv')))} clips including {len(files)} base motions, 400 hip hinges and 80 one-leg holds"
    )


if __name__ == "__main__":
    main()
