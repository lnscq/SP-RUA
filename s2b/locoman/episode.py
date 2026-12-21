"""A continuous Sparse5 rollout with the original ordered LocoMan criteria at 50 Hz."""

from pathlib import Path
import json

import mujoco as mj
import numpy as np

from s2b.agent import save
from s2b.model import DT
from s2b.policy import Policy, window
from s2b.verify import tracking
from s2b.curves import rot
from .scene import WARMUP, checker, validate_progress

FOCUS = {
    "lid": ("laptop001_display_bbox_collision", "laptop001_base_bbox_collision"),
    "kick": ("football_football_collision", "kick_football_crossbar"),
    "cart": (
        "pushable_hand_truck_hand_truck_frame_collision_02",
        "pushable_hand_truck_hand_truck_top_board_collision",
    ),
    "drawer": ("drawer_upper_handle_grip_collision", "drawer_top_071_can_base3_can_collision"),
    "pick": (
        "source_green_cylinder_on_square_table_green_cylinder_collision",
        "square_table_2real_05pct_tabletop_collision",
    ),
}


def jsonable(obj):
    return json.loads(json.dumps(obj, allow_nan=False, default=lambda x: x.tolist()))


class Driver:
    def __init__(self, w):
        self.w, self.m, self.d = w, w.m, w.reset()
        self.policy = Policy(w)
        self.hand = w.motor_type(w, self.d)
        self.steps = int(round(DT / self.m.opt.timestep))
        self.spec = w.scene["locoman"]
        self.task = self.spec["task"]
        self.focus = np.array([self.m.geom(g).id for g in FOCUS[self.task]])
        self.floor = self.m.geom("floor").id
        self.actor = w.m.body_rootid[w.m.geom_bodyid] == w.kp[0]
        self.role = np.zeros(self.m.ngeom, dtype=int)
        for g, b in enumerate(self.m.geom_bodyid):
            if self.actor[g]:
                self.role[g] = 5
                for h in range(2):
                    if b in w.hand_ids[h]:
                        self.role[g] = 1 + h
                    if b == w.kp[4 + h]:
                        self.role[g] = 3 + h
        self.n = 0
        ref = np.tile(w.profile.rest[None], (11, 1, 1))
        for _ in range(WARMUP):
            self.tick(ref, np.zeros(len(w.fingers)), 0.0)
        self.start = self.d.time

    def tick(self, ref, fingers, hold, detail=None):
        d = self.d
        est = self.policy.act(d, ref, hold)
        self.hand.decide(fingers)
        for j in range(self.steps):
            self.hand.step(d)
            if detail is not None:
                detail.ctrl[self.n, j] = d.ctrl
            mj.mj_step(self.m, d)
            if detail is not None:
                detail.contacts(self, j)
        mj.mj_forward(self.m, d)
        return est

    def run(self, cmd, formal=True, until=None, gain=1.6, vmax=0.38, detail=True):
        w, m, d = self.w, self.m, self.d
        cmd.check(len(w.fingers))
        limit = round(self.spec["seconds"] / DT)
        n = limit if formal else min(limit, len(cmd.ref) - 1)
        if until is not None:
            if formal:
                raise ValueError("cannot shorten a scored episode")
            n = min(n, round(until / DT))
        score = checker(w) if formal else None
        conditions = score.evaluate(d, 0.0) if score else None
        persistent = bool(getattr(score, "persistent_success", False))
        first = None
        log = Detail(self, n) if detail else None
        result = {}
        reason = "diagnostic"
        fields = dict(
            qpos=(m.nq,),
            qvel=(m.nv,),
            actual=(6, 7),
            palm=(2, 3),
            shaft=(12,),
            focus=(2, 3),
            orientation=(2, 3, 3),
            com=(3,),
            est=(3,),
        )
        out = {k: np.zeros((n + 1, *shape)) for k, shape in fields.items()}
        fall_ticks = 0
        for i in range(n + 1):
            self.n = i
            if i:
                if (
                    abs(d.time - self.start - i * DT) > 1e-7
                    or not np.isfinite(d.qpos).all()
                    or any(x.number for x in d.warning)
                ):
                    raise FloatingPointError(
                        f"MuJoCo issue at {i} ticks, t={d.time - self.start}, warnings {d.warning}"
                    )
            out["qpos"][i], out["qvel"][i] = d.qpos, d.qvel
            out["actual"][i], out["palm"][i] = w.poses(d), d.site_xpos[w.sites]
            out["focus"][i] = d.geom_xpos[self.focus]
            out["orientation"][i] = d.geom_xmat[self.focus].reshape(-1, 3, 3)
            out["shaft"][i], out["com"][i] = self.hand.motor.shaft, d.subtree_com[w.kp[0]]
            if i and score:
                conditions = score.evaluate(d, i * DT)
                if conditions.get("failure", False):
                    reason = conditions["reason"]
                    break
                if conditions["success"]:
                    if first is None:
                        first = i * DT
                    if not persistent:
                        reason = conditions["reason"]
                        break
                fallen = not getattr(score, "handles_fall_detection", False) and (
                    d.xpos[w.kp[0], 2] < 0.4 or d.xmat[w.kp[0], 8] < 0.25
                )
                fall_ticks = fall_ticks + 1 if fallen else 0
                if fall_ticks >= 25:
                    reason = "robot_fell"
                    break
                if i == limit:
                    reason = conditions["reason"] if conditions["success"] else "timeout"
            if i == n:
                break
            if not formal and d.qpos[2] < 0.3:
                break
            k = min(i, len(cmd.ref) - 1)
            ref = window(cmd.ref, k, d.qpos[:2], gain, vmax)
            out["est"][i + 1] = self.tick(ref, cmd.fingers[k], cmd.hold[k], log)
        out = {k: v[: i + 1] for k, v in out.items()}
        index = np.minimum(np.arange(i + 1), len(cmd.ref) - 1)
        out.update(
            time=np.arange(i + 1) * DT,
            ref=cmd.ref[index],
            fingers=cmd.fingers[index],
            hold=cmd.hold[index],
        )
        if log:
            out.update(log.arrays(i))
        if score:
            validate_progress(conditions)
            ok = conditions["success"] and not conditions.get("failure", False)
            result.update(
                status="success" if ok else "fail",
                reason=reason,
                criteria=conditions,
                normalized_score=conditions["normalized_score"],
                first_success_s=first,
                control_steps=i,
                physics_steps=self.steps * i,
                sim_seconds=i * DT,
                settle_seconds=WARMUP * DT,
                persistent=persistent,
                valid_trial=True,
                **self.spec,
            )
        result.update(metrics=diagnose(w, out), formal=formal)
        return out, jsonable(result)


class Detail:
    """Record forces and contacts between any robot segment and the environment."""

    def __init__(self, driver, n):
        self.ctrl = np.zeros((n, driver.steps, driver.m.nu))
        self.depth = np.zeros((n, driver.steps))
        self.stance = np.zeros((n, driver.steps, 2), bool)
        self.rows = []
        self.f = np.empty(6)

    def contacts(self, z, j):
        d = z.d
        if not d.ncon:
            return
        i = z.n
        a, b = d.contact.geom.T
        ar = z.actor[a]
        rob = np.where(ar, a, b)
        env = np.where(ar, b, a)
        part = z.role[rob]
        mask = ar | z.actor[b]
        self.stance[i, j, 0] = np.any((part == 3) & (env == z.floor))
        self.stance[i, j, 1] = np.any((part == 4) & (env == z.floor))
        self.depth[i, j] = max(0.0, -d.contact.dist[mask].min(initial=0.0))
        for k in np.flatnonzero(mask & ((env != z.floor) | ((part != 3) & (part != 4)))):
            mj.mj_contactForce(z.m, d, k, self.f)
            force = (1 if ar[k] else -1) * d.contact.frame[k].reshape(3, 3).T @ self.f[:3]
            self.rows.append((i, j, rob[k], env[k], part[k], d.contact.dist[k], self.f[0], *force))

    def arrays(self, n):
        return dict(
            ctrl=self.ctrl[:n],
            depth=self.depth[:n],
            stance=self.stance[:n],
            contacts=np.asarray(self.rows, dtype=float).reshape(-1, 10),
        )


def diagnose(w, o):
    pos, ang = tracking(o)
    pel = o["actual"][:, 0]
    points = o["focus"]
    tilt = np.degrees(np.arccos(np.clip(rot(pel[:, 3:]).as_matrix()[:, 2, 2], -1, 1)))
    task = w.scene["locoman"]["task"]
    m = dict(
        min_pelvis_height_m=pel[:, 2].min(),
        peak_pelvis_tilt_deg=tilt.max(),
        fall_seen=bool((pel[:, 2] < 0.4).any() or (tilt > 75.0).any()),
        pelvis_final_m=pel[-1, :3],
        wrist_mean_error_m=pos[:, 2:4].mean(),
        ankle_mean_error_m=pos[:, 4:].mean(),
        wrist_mean_angle_deg=ang[:, 2:4].mean(),
        initial_objects_m=points[0],
        final_objects_m=points[-1],
    )
    if task == "lid":
        a = o["qpos"][:, w.m.joint("laptop001_display_hinge").qposadr[0]]
        m.update(hinge_max_rad=a.max(), hinge_end_rad=a[-1], closure_deg=np.degrees(a.max() - a[0]))
    elif task == "kick":
        m.update(ball_farthest_x_m=points[:, 0, 0].max(), ball_end_m=points[-1, 0])
    elif task == "cart":
        m.update(
            cart_advance_m=points[-1, 0, 0] - points[0, 0, 0],
            cart_lateral_m=points[-1, 0, 1] - points[0, 0, 1],
        )
    elif task == "drawer":
        gap = o["qpos"][:, w.m.joint("drawer_upper_drawer_slide").qposadr[0]]
        m.update(
            max_drawer_m=gap.max(),
            end_drawer_m=gap[-1],
            can_end_m=points[-1, 1],
            can_peak_lift_m=points[:, 1, 2].max() - points[0, 1, 2],
        )
    else:
        m.update(
            cylinder_peak_m=points[:, 0, 2].max(),
            cylinder_lift_m=points[:, 0, 2].max() - points[0, 0, 2],
            cylinder_end_m=points[-1, 0],
        )
    if "contacts" in o:
        c = o["contacts"]
        touches = {}
        for gid in np.unique(c[:, 3].astype(int)):
            q = c[c[:, 3] == gid]
            touches[w.m.geom(gid).name] = dict(
                first_s=q[0, 0] * DT + q[0, 1] * w.m.opt.timestep,
                last_s=q[-1, 0] * DT + q[-1, 1] * w.m.opt.timestep,
                segments=[
                    ("left_hand", "right_hand", "left_foot", "right_foot", "body")[i - 1]
                    for i in np.unique(q[:, 4].astype(int))
                ],
                peak_normal_N=q[:, 6].max(),
                peak_depth_m=max(0.0, -q[:, 5].min()),
                integrated_force_Ns=q[:, 7:].sum(0) * w.m.opt.timestep,
            )
        m.update(
            touches=touches,
            max_depth_m=o["depth"].max(initial=0.0),
            zero_stance_fraction=(~o["stance"].any(-1)).mean(),
        )
        if w.extra_act.size:
            assert not np.any(o["ctrl"][:, :, w.extra_act])
    return m


def save_run(folder, cmd, log, result):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "result.json", result)
    save(folder / "compile.json", jsonable(dict(phases=cmd.phases, **cmd.stats)))
    np.savez_compressed(folder / "command.npz", ref=cmd.ref, fingers=cmd.fingers, hold=cmd.hold)
    np.savez_compressed(folder / "rollout.npz", **log)
