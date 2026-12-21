"""Object-independent SE(3) motions for the LocoMan benchmark.

Walk uses alternating foot support and a smoothed zero moment point preview.
The control interface is six poses and O6 synergies throughout.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import convolve1d

from s2b.model import DT
from s2b.curves import degrees, quat, rot, smooth, LIMITS
from s2b.plan import target_wrist, synergy, limit_reach
from s2b.sim import Command

SIDES = ("left", "right")
SIGNS = (1, -1)


def yaw(radians):
    return R.from_euler("z", np.asarray(radians)[..., None])


def linpose(start, end, u):
    u = np.atleast_1d(u)
    xyz = start[None, :, :3] + (end - start)[None, :, :3] * u[:, None, None]
    a = rot(start[:, 3:])
    w = (a.inv() * rot(end[:, 3:])).as_rotvec()
    b = R.from_rotvec((u[:, None, None] * w[None]).reshape(-1, 3))
    q = quat(
        R.from_matrix((a.as_matrix()[None] @ b.as_matrix().reshape(len(u), -1, 3, 3)).reshape(-1, 3, 3))
    )
    return np.concatenate([xyz, q.reshape(len(u), -1, 4)], axis=-1)


def raised(u):
    return smooth(np.minimum(u, 1 - u) * 2)


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def preview(zmp, tau):
    # Inverse of the linear inverted pendulum with constant COM height.
    t = np.arange(-round(5 * tau / DT), round(5 * tau / DT) + 1) * DT
    k = np.exp(-abs(t) / tau)
    return convolve1d(zmp, k / k.sum(), axis=0, mode="nearest")


class Path:
    def __init__(self, w):
        self.w = w
        self.p = w.profile
        self.base = self.p.rest.copy()
        self.xy = self.base[0, :2].copy()
        self.yaw = float(w.scene.get("root_yaw", 0))
        self.rel = yaw(-self.yaw).apply(self.base[:, :3] - self.base[0, :3])
        self.rot = yaw(-self.yaw) * rot(self.base[:, 3:])
        self.current = self.base.copy()
        self.f = np.zeros(12)
        self.h = 0
        self.refs = [self.current[None]]
        self.fs = [self.f[None]]
        self.hs = [np.zeros(1)]
        self.ticks = 0
        self.phases = {}
        self.stats = dict(clipped={}, dilation={})

    def add(self, name, batch, f=None, hold=None):
        if name in self.phases:
            raise ValueError("duplicate phase name " + name)
        n = len(batch) - 1
        if n < 1 or not np.allclose(self.current[:, :3], batch[0, :, :3], atol=1e-7):
            raise ValueError("discontinuous transition in " + name)
        start = self.ticks * DT
        self.ticks += n
        self.phases[name] = [start, self.ticks * DT]
        self.refs.append(batch[1:])
        self.current = batch[-1].copy()
        newf = self.f if f is None else np.asarray(f)
        self.fs.append(self.f[None] + smooth(np.arange(1, n + 1) / n)[:, None] * (newf - self.f)[None])
        self.f = newf.copy()
        if hold is not None:
            self.h = hold
        self.hs.append(np.full(n, float(self.h)))

    def pose(self, name, sec, **k):
        b = self.current.copy()
        f = self.f.copy()
        if "body" in k:
            dx, dy, drop, pitch, turn, *other = k["body"]
            roll = other[0] if other else 0
            y0 = yaw(self.yaw)
            b[0, :3] = np.r_[self.xy, self.base[0, 2]] + y0.apply([dx, dy, -drop])
            rp = y0 * degrees([roll, 0.84 * pitch, 0])
            b[0, 3:] = quat(rp)
            b[1, :3] = b[0, :3] + rp.apply(self.rel[1])
            b[1, 3:] = quat(y0 * degrees([roll, pitch, turn]))
        for i, s in enumerate(SIDES):
            v = k.get(s)
            if v == "rest":
                b[2 + i, :3] = b[0, :3] + yaw(self.yaw).apply(self.rel[i + 2])
                b[2 + i, 3:] = quat(yaw(self.yaw) * self.rot[i + 2])
            elif v is not None:
                r = degrees(v[3:6])
                b[i + 2] = target_wrist(self.p, i, np.asarray(v[:3]), r)
            if s + "_foot" in k:
                foot = k[s + "_foot"]
                b[4 + i, :3] = foot[:3]
                b[4 + i, 3:] = quat(degrees(foot[3:6]))
            fingers = k.get(s + "_hand")
            if fingers is not None:
                f[6 * i : 6 * i + 6] = (
                    synergy(*fingers, robot="g1_o6") if isinstance(fingers[0], str) else fingers
                )
        cut = limit_reach(self.p, b)
        if cut.max() > 1e-5:
            self.stats["clipped"][name] = cut.tolist()
        peak = (2.25 * np.linalg.norm((b - self.current)[:, :3], axis=-1) / LIMITS).max()
        if peak > sec:
            self.stats["dilation"][name] = float(peak / sec)
        n = max(1, int(np.ceil(max(sec, peak) / DT - 1e-8)))
        self.add(name, linpose(self.current, b, smooth(np.linspace(0, 1, n + 1))), f, k.get("hold"))

    def wait(self, name, sec):
        self.add(name, np.tile(self.current[None], (round(sec / DT) + 1, 1, 1)))

    def walk(
        self,
        name,
        to,
        steps=None,
        period=0.64,
        rise=0.065,
        lead="left",
        width=0.10,
        tau=0.245,
        support=0.97,
        double=0.16,
        arms="swing",
        bend=0.01,
        swing=0.065,
        advance=0.0,
        strike=0.0,
        turn=0.0,
    ):
        end = np.asarray(to[:2], float)
        dyaw = wrap(np.deg2rad(to[2]) - self.yaw)
        diff = end - self.xy
        dist = np.linalg.norm(diff)
        if steps is None:
            steps = max(2, int(np.ceil(max(dist / 0.128, abs(dyaw) / 0.24))) + 1)
        lead = SIDES.index(lead)
        pts = [self.current[4:].copy()]
        centers = [self.xy.copy()]
        headings = [self.yaw]
        for j in range(steps):
            k = (lead + j) % 2
            r = min(1.0, (j + 1) / (steps - 1))
            g = self.yaw + dyaw * r
            center = self.xy + r * diff
            f = pts[-1].copy()
            f[k, :3] = np.r_[center, self.base[4, 2]] + yaw(g).apply(
                [self.rel[4 + k, 0], SIGNS[k] * width, 0.0]
            )
            f[k, 3:] = quat(yaw(g))
            pts.append(f)
            centers.append(center)
            headings.append(g)
        # In double support both feet are stationary. During single support
        # interpolate in the swing foot frame with bounded peak speed.
        period = max(
            period,
            max(
                np.linalg.norm((b - a)[:, :3], axis=-1).max() * 2.25 / 0.845 / (1 - double)
                for a, b in zip(pts, pts[1:])
            ),
            4.5 * rise / 0.845 / (1 - double),
        )
        nstep = int(np.ceil(period / DT - 1e-8))
        pad = round(max(0.7, 3.8 * tau) / DT)
        total = 2 * pad + nstep * steps
        n = total + 1
        idx = np.arange(n)
        foot = np.tile(pts[0][None], (n, 1, 1))
        zmp = np.tile(self.xy[None], (n, 1))
        head = np.full(n, self.yaw)
        hip = np.zeros((n, 1))
        stride = np.zeros(n)
        for j in range(steps):
            k = (lead + j) % 2
            start = pad + j * nstep
            uu = (idx - start) / nstep
            u = np.clip((uu - double / 2) / (1 - double), 0.0, 1.0)
            p = smooth(u)
            mid = raised(u)
            seg = linpose(pts[j], pts[j + 1], p)
            seg[:, k, 2] += mid * rise
            if strike:
                pitch = strike * mid * (2 * u - 1)
                seg[:, k, 3:] = quat(
                    rot(seg[:, k, 3:]) * R.from_euler("y", pitch[:, None], degrees=True)
                )
            foot[start:] = seg[start:]
            c0, c1 = centers[j : j + 2]
            stance = pts[j][1 - k, :2]
            zmp[start : start + nstep] = (1 - support) * 0.5 * (c0 + c1) + support * stance
            head += wrap(headings[j + 1] - headings[j]) * p
            hip[:, 0] += mid
            stride += SIGNS[k] * mid
        zmp[pad + nstep * steps :] = end
        com = preview(zmp, tau)
        if advance:
            com += advance * np.gradient(com, DT, axis=0)
        fade = smooth(idx / pad) * smooth((total - idx) / pad)
        com[:pad] = com[:pad] * fade[:pad, None] + (1 - fade[:pad, None]) * self.xy
        com[-pad:] = com[-pad:] * fade[-pad:, None] + (1 - fade[-pad:, None]) * end
        a = self.current[0, :2] - self.xy
        body = np.c_[
            com + yaw(head - self.yaw).apply(np.r_[a, 0.0])[:, :2],
            self.current[0, 2] - fade * bend + hip[:, 0] * 0.01,
        ]
        batch = np.tile(self.current[None], (n, 1, 1))
        batch[:, 4:] = foot
        body_r = yaw(head)
        for j in range(4):
            rel = yaw(-self.yaw).apply(self.current[j, :3] - self.current[0, :3])
            rr = yaw(-self.yaw) * rot(self.current[j, 3:])
            batch[:, j, :3] = body + body_r.apply(rel)
            batch[:, j, 3:] = quat(body_r * rr)
            if j in (2, 3) and arms == "swing":
                batch[:, j, :3] += body_r.apply(np.c_[-SIGNS[j - 2] * stride * swing, np.zeros((n, 2))])
        self.xy = end
        self.yaw += dyaw
        self.add(name, batch)

    def finish(self):
        ref = np.concatenate(self.refs)
        # Keep quaternion signs continuous across a 180-degree turn.
        for i in range(6):
            s = np.sum(ref[:-1, i, 3:] * ref[1:, i, 3:], axis=1)
            ref[1:, i, 3:] *= np.cumprod(np.where(s < 0.0, -1.0, 1.0))[:, None]
        v = np.linalg.norm(np.diff(ref[:, :, :3], axis=0), axis=2) / DT
        self.stats.update(peak_m_s=v.max(axis=0).tolist(), speed_ratio=float((v / LIMITS).max()))
        cmd = Command(ref, np.concatenate(self.fs), np.concatenate(self.hs), self.phases, self.stats)
        cmd.check(len(self.w.fingers))
        return cmd


def compile_phases(w, phases):
    path = Path(w)
    for ph in phases:
        opts = dict(ph)
        fn = {"walk": path.walk, "pose": path.pose, "wait": path.wait}[opts.pop("op")]
        fn(**opts)
    return path.finish()
