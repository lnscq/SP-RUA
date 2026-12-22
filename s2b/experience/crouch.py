"""Reach near a support lower than the knee, test the grip, and stand while holding."""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from s2b.agent import save
from s2b.locoman.motion import Path
from s2b.onboard.reflect import read
from s2b.onboard.skills import neutral

from .bilateral import coerce
from .coupling import active_hand, at, stretch
from .hardware import frame
from .practice import execute, parallel
from .resets import TRAIN, ids
from .sensitivity import Guided, cap
from .shifts import offset


def make(f, k):
    p = Path(neutral())
    c = np.array(f["center"])
    a = float(np.arctan2(c[1], c[0]))
    yaw = float(np.degrees(a))
    u, v = frame(a)
    z = np.array([0.0, 0.0, 1.0])
    s = k.get("hand", -1)
    hand = "left" if s > 0 else "right"
    free = "right" if s > 0 else "left"
    start = c - k["stand"] * u - s * k["spacing"] * v
    n = max(3, int(np.ceil(max(np.linalg.norm(start[:2]) / 0.13, abs(a) / 0.23))) + 1)
    p.walk(
        "approach",
        [*start[:2], yaw],
        steps=n,
        period=0.57,
        tau=0.256,
        rise=0.047,
        lead="left" if start[1] > 0 else "right",
        swing=0.036,
    )
    down = np.clip((0.27 - c[2]) / 0.19, 0.0, 1.0)
    drop = k["drop"] - 0.074 * (1.0 - down)
    bend = k["bend"] - 11 * (1.0 - down)
    hip = k.get("hip", -0.045)
    tip = k["pitch"]
    roll = s * k.get("roll", 0.0)
    twist = yaw + s * k.get("twist", 0.0)
    # Define a grasp centre inside the fingers. Retarget it to the palm site.
    r = Rotation.from_euler("xyz", [roll, tip, twist], degrees=True)
    aim = c - r.apply([0.0265, -s * 0.032, 0.012]) + k["dx"] * u + k["dz"] * z + s * k["dy"] * v
    high = k.get("above", 0.070)
    outside = aim + s * k["outside"] * v + high * z
    ready = [0.006, k.get("opp", 1.13), 0.046, 0.046, 0.046, 0.046]
    grip = [k.get("thumb", 0.34), ready[1], *([k.get("grip", 1.17)] * 4)]

    def reach(name, t, pos, ratio, angle, shape):
        counter = (
            np.r_[start[:2], 0.65 - 0.32 * ratio]
            + u * (0.08 - 0.046 * ratio)
            - s * v * (0.257 + 0.088 * ratio)
        )
        body = [
            hip * ratio,
            k.get("sway", 0.0) * s * ratio,
            drop * ratio,
            bend * ratio,
            k.get("turn", 0.0) * s * ratio,
            k.get("tilt", 0.0) * s * ratio,
        ]
        p.pose(
            name,
            t,
            body=body,
            **{hand: [*pos, roll, angle, twist], hand + "_hand": shape, free: [*counter, 0.0, 47.0, yaw]},
        )

    reach("preshape", 1.58, outside - 0.085 * u + 0.25 * z, 0.52, tip * 0.74, ready)
    reach("outside", 1.66, outside, 1.0, tip, ready)
    p.wait("inspect", 0.42)
    reach("surround", 1.0, aim, 1.0, tip, ready)
    p.wait("settle", 0.54)
    p.pose("grasp", 1.12, **{hand + "_hand": grip})
    reach("lift", k.get("rise_time", 1.04), aim + 0.108 * z, k.get("low_test", 0.82), tip, grip)
    up = start.copy()
    up[2] = 0.82
    up += 0.31 * u + s * 0.21 * v
    reach("transport", k.get("rise_duration", 2.34), up, 0.0, tip * k.get("angle_ratio", 0.61), grip)
    p.wait("observe", 1.36)
    cmd = stretch(p.finish(), {"grasp": 1.32})
    a = 0 if s == 1 else 6
    cmd.fingers[:, a + 1] = ready[1]
    cmd.fingers[at(cmd, "grasp", True) :, a : a + 6] = grip
    cmd.check(12)
    return cmd


class Lower(Guided):
    def __init__(self, cmd, f, k):
        super().__init__(cmd, f, k)
        self.target[2] += k.get("center_z", 0.013)
        self.surface = None
        if k.get("face"):
            self.looks.add(at(cmd, "preshape"))

    def __call__(self, cmd, i, odom, q, rgb, lens):
        if self.k.get("face") and i in [at(cmd, "preshape"), at(cmd, "inspect")]:
            from .upper_face import combine, observe

            top = observe(self.f, rgb, lens.K, *odom.camera(lens))
            if i == at(cmd, "preshape"):
                self.surface = top
            else:
                point = combine(self.surface, top)
                self.changes.append(
                    dict(
                        tick=i,
                        event="upper_face",
                        first=self.surface,
                        second=top,
                        confirmed=point is not None,
                    )
                )
                if point is not None:
                    self.target[:2] += self.k["face"] * cap(point[:2] - self.target[:2], 0.055)
                    self.first = None
                    self.surface = point
        super().__call__(cmd, i, odom, q, rgb, lens)

    def proposal(self, odom, lens, rgb):
        if isinstance(self.surface, np.ndarray):
            return None
        return super().proposal(odom, lens, rgb)

    def local(self, cmd, i, odom, photo, lens):
        super().local(cmd, i, odom, photo, lens)
        if "residual" not in self.k:
            return
        # Learn a common shift in the grasp frame, never a world-space acquisition point.
        u, v = frame(float(np.arctan2(self.f["center"][1], self.f["center"][0])))
        x, y, z = self.k["residual"]
        bias = cap(x * u + self.s * y * v + np.r_[0.0, 0.0, z], 0.055)
        self.shift(cmd, i, at(cmd, "surround"), bias)
        self.changes.append(dict(tick=i, event="bias", shift=bias.tolist()))


def analyze(cmd, f, k, signal):
    h = active_hand(cmd)
    wr = signal["poses"][:, 2 + h]
    rot = Rotation.from_quat(wr[:, 3:], scalar_first=True)
    center = wr[:, :3] + rot.apply([0.14, -0.051 if h == 0 else 0.051, 0.012])
    q = signal["fingers"][:, 6 * h : 6 * h + 6]
    req = signal["requests"][:, 6 * h : 6 * h + 6]
    lag = req - q
    status = {}
    for name in ("inspect", "surround", "grasp", "lift", "transport", "observe"):
        j = at(cmd, name)
        x = np.median(lag[j - 15 : j, 2:], axis=0)
        load = float(np.std(x) + 0.12 * np.mean(abs(x)))
        status[name] = dict(
            center=center[j].tolist(),
            offset=(center[j] - f["center"]).tolist(),
            hips=float(signal["poses"][j, 0, 2]),
            load=load,
            fingers=q[j].tolist(),
        )
    dist = np.linalg.norm(status["grasp"]["offset"])
    height = float(status["observe"]["hips"])
    bal = np.clip((height - 0.49) / 0.18, 0, 1)
    lift = np.clip((status["observe"]["center"][2] - center[at(cmd, "grasp"), 2]) / 0.43, 0, 1)
    loads = [status[key]["load"] for key in ("lift", "transport", "observe")]
    holding = np.clip((min(loads) - 0.00035) / 0.0022, 0, 1) * lift
    reward = bal * (0.81 * holding + 0.19 * np.exp(-dist / 0.055))
    return dict(reward=float(reward), held=float(holding), error=float(dist), up=float(bal), status=status)


def trial(dst, i, v, j, f, k):
    src = dst if v == 0 else dst / f"shift{v}"
    path = src / f"{i:06d}" / f"{j:04d}"
    if (path / "experience.json").exists():
        r = read(path / "experience.json")
        assert r["params"] == k and r["features"] == f
        return r
    cmd = make(f, k)
    policy = Lower(cmd, f, k)
    looks = {at(cmd, key) for key in cmd.phases}
    n = len(cmd.ref) + 10
    data = execute(i, cmd, path, ticks=n, policy=policy, looks=looks, perturb=offset(i, v) if v else None)
    score = analyze(cmd, f, k, data)
    rec = dict(
        episode=i,
        variation=v,
        candidate=j,
        group="low",
        params=k,
        features=f,
        changes=policy.changes,
        duration=n / 50.0,
        **score,
    )
    save(path / "experience.json", rec)
    return rec


def options(n):
    for j, x in enumerate(qmc.LatinHypercube(d=16, seed=63279).random(n)):
        z = x * 2.0 - 1 if j >= 4 else np.zeros_like(x)
        top = j % 4 >= 2
        yield coerce(
            dict(
                stand=0.37 + 0.064 * z[0],
                spacing=0.165 + 0.042 * z[1],
                drop=0.315 + 0.047 * z[2],
                bend=60.0 + 14 * z[3],
                pitch=(74 if top else 45) + 12 * z[4],
                hip=-0.063 + 0.061 * z[5],
                sway=0.039 * z[6],
                tilt=-9.0 + 12 * z[7],
                turn=-12 + 14 * z[8],
                dx=0.016 * z[9],
                dy=0.018 * z[10],
                dz=0.015 + 0.016 * z[11],
                roll=19 * z[12],
                twist=18 * z[13],
                outside=0.025 if top else 0.074,
                above=0.115 if top else 0.051,
                cap=0.113,
                gain=0.88 + 0.24 * z[14] if j not in (1, 3) else 0.0,
                lat_cap=0.069,
                lat_gain=1.0,
                z_gain=1.0,
                min_score=0.59,
                trust=1.0,
                sight=0.90,
                fine=0.61 if j not in (1, 3) else 0.0,
                center_z=0.013 + 0.013 * z[15],
            )
        )


def rows():
    return [r for r in read(TRAIN / "perception.json") if r["op"] == "low"]


def report(results):
    for j in sorted({r["candidate"] for r in results}):
        s = [r for r in results if r["candidate"] == j]
        print(
            j,
            len(s),
            sum(r["held"] > 0.8 for r in s),
            sum(r["up"] > 0.7 for r in s),
            round(np.mean([r["reward"] for r in s]), 3),
            np.round(np.median([r["status"]["grasp"]["offset"] for r in s], 0), 3),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--dest", default="crouch")
    a = p.parse_args()
    out = TRAIN / a.dest
    jobs = [
        (out, r["i"], 0, j, r["features"], k)
        for j, k in enumerate(options(a.count))
        for r in rows()
        if r["v"] == 0 and r["i"] in ids("train")
    ]
    result = parallel(trial, jobs, a.workers)
    report(result)
    save(out / "summary.json", result)
