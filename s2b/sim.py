"""Uninterrupted MuJoCo rollouts. No qpos writes after the initial reset."""

from dataclasses import dataclass, field
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .model import DT, SUBSTEPS
from .policy import Policy, window


@dataclass
class Command:
    ref: np.ndarray
    fingers: np.ndarray
    hold: np.ndarray
    phases: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    @property
    def time(self):
        return np.arange(len(self.ref)) * DT

    def check(self, width):
        n = len(self.ref)
        if (
            self.ref.shape != (n, 6, 7)
            or self.fingers.shape != (n, width)
            or self.hold.shape != (n,)
            or n < 2
        ):
            raise ValueError("bad command dimensions")
        for a in (self.ref, self.fingers, self.hold):
            if not np.isfinite(a).all():
                raise ValueError("NaN/Inf in command")
        if not np.allclose(np.linalg.norm(self.ref[:, :, 3:], axis=-1), 1.0, atol=1e-7):
            raise ValueError("non-unit quaternion")


class ContactMeter:
    """Classify contacts at 500 Hz. Record forces on the dynamic target in world axes."""

    def __init__(self, w, target, n):
        m = w.m
        self.m = m
        self.target = m.geom(target).id if target else -1
        self.floor = m.geom("floor").id
        self.groups = np.zeros(m.ngeom, dtype=np.int8)
        self.digits = np.zeros(m.ngeom, dtype=np.int8)
        for gid, bid in enumerate(m.geom_bodyid):
            name = m.body(bid).name
            for h in range(2):
                if bid in w.hand_ids[h]:
                    self.groups[gid] = h + 1
                    if "_finger" in name:
                        self.digits[gid] = int(name[8])
                    elif w.is_g1:
                        for digit, label in enumerate(("thumb", "index", "middle", "ring", "pinky"), 1):
                            if "_" + label + "_" in name:
                                self.digits[gid] = digit
            if bid in w.kp[4:]:
                self.groups[gid] = 3 + int(bid == w.kp[5])
            elif m.body_rootid[bid] == w.kp[0] and self.groups[gid] == 0:
                self.groups[gid] = 5
        self.log = {
            "depth": np.zeros(n),
            "hand_depth": np.zeros(n),
            "contacts": np.zeros((n, 2), dtype=int),
            "force": np.zeros((n, 2, 3)),
            "normal": np.zeros((n, 2)),
            "finger_mask": np.zeros((n, 2), dtype=int),
            "support": np.zeros(n, dtype=bool),
            "stance": np.zeros((n, 2), dtype=bool),
            "bad_contact": np.zeros(n, dtype=bool),
        }
        self.f = np.zeros(6)

    def sample(self, d, k):
        if d.ncon == 0:
            return
        out = self.log
        pair, dist = d.contact.geom, d.contact.dist
        out["depth"][k] = max(0.0, -dist.min())
        # One environment geom and one robot geom, or two environment geoms.
        parts = self.groups[pair].sum(axis=1)
        out["stance"][k] = [(parts == 3).any(), (parts == 4).any()]
        out["bad_contact"][k] = (
            (parts == 5).any()
            or ((parts == 1) | (parts == 2)).any()
            and (((parts == 1) | (parts == 2)) & ~(pair == self.target).any(axis=1)).any()
            or (((parts == 3) | (parts == 4)) & ~(pair == self.floor).any(axis=1)).any()
        )
        if self.target < 0:
            return
        for i in np.flatnonzero((pair == self.target).any(axis=1)):
            first = pair[i, 0] == self.target
            gid = pair[i, 1 if first else 0]
            side = self.groups[gid] - 1
            if side not in (0, 1):
                out["support"][k] = True
                continue
            out["hand_depth"][k] = max(out["hand_depth"][k], -dist[i])
            mj.mj_contactForce(self.m, d, i, self.f)
            out["force"][k, side] += (-1 if first else 1) * (
                d.contact.frame[i].reshape(3, 3).T @ self.f[:3]
            )
            out["normal"][k, side] += self.f[0]
            out["contacts"][k, side] += 1
            if self.digits[gid]:
                out["finger_mask"][k, side] |= 1 << (self.digits[gid] - 1)


def com_margin(d, meter, com):
    """Signed planar distance to nearest supporting line of the floor contact hull."""
    pairs = d.contact.geom
    part = meter.groups[pairs].sum(axis=1)
    mask = ((part == 3) | (part == 4)) & (pairs == meter.floor).any(axis=1)
    pts = d.contact.pos[mask, :2]
    if len(pts) < 3:
        return -1.0
    try:
        edges = ConvexHull(pts).equations
    except QhullError:
        return -1.0
    return -float((edges[:, :2] @ com[:2] + edges[:, 2]).max())


def run(w, cmd, target=None, gain=1.6, vmax=0.38, log_contacts=True):
    cmd.check(len(w.fingers))
    n = len(cmd.ref)
    d = w.reset()
    ctrl = Policy(w)
    m = w.m
    hand = w.motor_type(w, d) if w.motor_type else None
    tid = m.body(target).id if target else None
    out = dict(
        time=cmd.time,
        ref=cmd.ref,
        fingers=cmd.fingers,
        hold=cmd.hold,
        qpos=np.empty((n, m.nq)),
        qvel=np.empty((n, m.nv)),
        ctrl=np.empty((n - 1, m.nu)),
        load=np.empty((n - 1, 3)),
        actual=np.empty_like(cmd.ref),
        palm=np.empty((n, 2, 3)),
        com=np.empty((n, 3)),
    )
    if hand:
        out["shaft"] = np.empty((n, len(w.fingers)))
        out["finger_ctrl_500hz"] = np.empty(((n - 1) * SUBSTEPS, len(w.fingers)))
    if target:
        out["object"] = np.empty((n, 7))
        out["object_velocity"] = np.empty((n, 6))
    if log_contacts:
        out["com_margin"] = np.empty(n)
    meter = ContactMeter(w, target, (n - 1) * SUBSTEPS) if log_contacts else None
    for i in range(n):
        out["qpos"][i], out["qvel"][i] = d.qpos, d.qvel
        out["actual"][i] = w.poses(d)
        out["palm"][i], out["com"][i] = d.site_xpos[w.sites], d.subtree_com[w.kp[0]]
        if meter:
            out["com_margin"][i] = com_margin(d, meter, out["com"][i])
        if tid is not None:
            out["object"][i, :3], out["object"][i, 3:] = d.xpos[tid], d.xquat[tid]
            adr = m.jnt_dofadr[m.body_jntadr[tid]]
            out["object_velocity"][i] = d.qvel[adr : adr + 6]
        if hand:
            out["shaft"][i] = hand.motor.shaft
        if i == n - 1:
            break
        horizon = window(cmd.ref, i, d.qpos[:2], gain, vmax)
        out["load"][i] = ctrl.act(d, horizon, cmd.hold[i])
        if hand:
            hand.decide(cmd.fingers[i])
        else:
            d.ctrl[w.finger_act] = cmd.fingers[i]
        if meter or hand:
            for j in range(SUBSTEPS):
                k = i * SUBSTEPS + j
                if hand:
                    hand.step(d)
                    out["finger_ctrl_500hz"][k] = d.ctrl[w.finger_act]
                if j == 0:
                    out["ctrl"][i] = d.ctrl
                mj.mj_step(m, d)
                # In implicitfast, fields contact/force are for the start of this substep.
                if meter:
                    meter.sample(d, k)
        else:
            out["ctrl"][i] = d.ctrl
            mj.mj_step(m, d, nstep=SUBSTEPS)
        mj.mj_forward(m, d)
        if abs(d.time - (i + 1) * DT) > 1e-7 or not np.isfinite(d.qpos).all():
            raise FloatingPointError(f"simulation reset/diverged at control tick {i}")
    if meter:
        out.update(meter.log)
    return out
