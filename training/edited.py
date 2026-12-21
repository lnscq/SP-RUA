"""O6-specific fine tuning on sparse targets. The constants below are local choices.

Draw a smooth bounded edit field in GPU memory at library initialization.
Both real and imagined rollouts refer to the same edited frame, independently
of the observed robot pose. A fixed field per run keeps replay consistent.
"""

import torch
import partymimic.mdp as mdp
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.rotations import mv3, mm3, rot_angle_sq, so3_exp, so3_log, yaw_mat

set_base_interface = MotionLib.set_interface


@torch.no_grad()
def set_edited_interface(self, interface, tracked, obs_err="none"):
    set_base_interface(self, interface, tracked, obs_err)
    if interface != "sparse5" or self.lazy_fk:
        raise ValueError("O6 editing expects sparse5 with a materialized FK library")
    dev = self.device
    gen = torch.Generator(device=dev).manual_seed(529009)
    n = self.num_frames
    step = 80
    f = torch.arange(n, device=dev)
    ids = self.clip_id
    local = f - self.clip_start[ids]
    u = (local % step).float() / step
    blend = (u**3 * (10 - 15 * u + 6 * u**2))[:, None, None]
    k = self.clip_start[ids] // step + 2 * ids + local // step
    bank = torch.rand((n // step + 2 * len(self.names) + 4, 5, 6), device=dev, generator=gen) * 2 - 1
    # Torso orientation, both wrists, both ankles. Keep feet flat in stance.
    scales = torch.tensor(
        [
            [0, 0, 0, 0.065, 0.095, 0.1],
            [0.033, 0.036, 0.032, 0.21, 0.22, 0.24],
            [0.033, 0.036, 0.032, 0.21, 0.22, 0.24],
            [0.012, 0.012, 0.012, 0.065, 0.07, 0.1],
            [0.012, 0.012, 0.012, 0.065, 0.07, 0.1],
        ],
        device=dev,
    )
    enabled = (torch.rand((len(self.names),), device=dev, generator=gen) > 0.23)[ids]
    edits = torch.lerp(bank[k], bank[k + 1], blend) * scales * enabled[:, None, None]
    swing = ((self.kp_p[:, 4:, 2] - 0.042) / 0.08).clamp(0.0, 1.0)
    edits[:, 3:, 2:5] *= swing[..., None]
    p = self.kp_p[:, 1:] + edits[..., :3]
    R = so3_exp(edits[..., 3:]) @ self.kp_R[:, 1:]
    after = torch.minimum(f + 1, self.clip_end[ids])
    before = torch.maximum(f - 1, self.clip_start[ids])
    inv = 1.0 / ((after - before).clamp(min=1) * CONTROL_DT)
    v = (p[after] - p[before]) * inv[:, None, None]
    w = so3_log(R[after] @ R[before].transpose(-1, -2)) * inv[:, None, None]
    sel = self.kp[1:]
    self.body_p[:, sel], self.body_R[:, sel] = p, R
    self.body_v[:, sel], self.body_w[:, sel] = v, w
    self.kp_p[:, 1:], self.kp_R[:, 1:] = p, R
    print(
        f"O6 sparse edits on {int(enabled.sum())}/{n} frames, knot interval {step * CONTROL_DT:.2f}s",
        flush=True,
    )


def sparse_reward(self, S, f, a, a_prev, terms=False, w_contact=0.0):
    """Emphasize hand/foot accuracy, planted feet and rest-state damping."""
    c, m = self.cfg, self.motion
    p, R, v, w, q, qd = S
    bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
    rp, rR = m.root_p[f], m.root_R[f]
    dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    mp, mR, mv, mw = m.bodies(f)
    relp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mp - rp.unsqueeze(-2))
    relR = mm3(dR.unsqueeze(-3), mR)
    dp = ((relp - bp) ** 2).sum(-1)
    dr = rot_angle_sq(relR, bR)
    dv = ((mv - bv) ** 2).sum(-1)
    dw = ((mw - bw) ** 2).sum(-1)
    ep, er = dp.mean(-1), dr.mean(-1)
    root = ((p - rp) ** 2).sum(-1)
    # Center of mass may move in the support polygon to keep balance.
    rp_err = ((p[..., 2] - rp[..., 2]) / 0.085) ** 2 + ((p[..., :2] - rp[..., :2]) / 0.25).square().sum(
        -1
    )
    keep = (
        0.5 * torch.exp(-ep / c.body_pos_std**2)
        + 0.5 * torch.exp(-er / c.body_ori_std**2)
        + 0.65 * torch.exp(-dv.mean(-1) / c.body_linvel_std**2)
        + 0.6 * torch.exp(-dw.mean(-1) / c.body_angvel_std**2)
        + 0.4 * torch.exp(-rp_err)
        + 0.45 * torch.exp(-rot_angle_sq(rR, R) / c.root_ori_std**2)
    )
    hands, feet = self.wrists, self.feet
    wrist = torch.exp(-dp[..., hands] / c.wrist_std**2).mean(-1)
    rotation = torch.exp(-dr[..., hands] / c.wrist_ori_std**2).mean(-1)
    stance = m.ref_contact[f]
    foot = torch.exp(-dp[..., feet] / 0.041**2 - dr[..., feet] / 0.19**2).mean(-1)
    stick = (stance * torch.exp(-dw[..., feet] / 0.9**2 - dv[..., feet] / 0.16**2)).mean(-1)
    desired_speed = mv[..., hands + feet, :].square().sum(-1).mean(-1)
    still = torch.exp(-desired_speed / 0.045**2) * (wrist * foot).detach()
    damping = torch.exp(-qd.square().mean(-1) / 0.19**2 - w.square().sum(-1) / 0.3**2)
    track = (
        keep
        + c.w_wrist * wrist
        + c.w_wrist_ori * rotation
        + 0.72 * foot
        + c.w_foot * stick
        + 0.26 * still * damping
    )
    rate = (a - a_prev).square().sum(-1)
    limit = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
    score = (track + c.w_action_rate * rate + c.w_joint_limit * limit) * CONTROL_DT
    if w_contact > 0:
        isdown = torch.sigmoid((0.045 - bp[..., feet, 2]) / 0.005)
        slip = bv[..., feet, :2].square().sum(-1)
        score = (
            score
            + w_contact
            * (1 - (isdown - stance) ** 2 + stance * torch.exp(-slip / 0.20**2)).mean(-1)
            * CONTROL_DT
        )
    if terms:
        return score, dict(
            track=track * CONTROL_DT,
            e_body_pos=ep,
            e_body_ori=er,
            e_root_pos=root,
            action_rate=rate,
            joint_limit=limit,
        )
    return score


def install():
    MotionLib.set_interface = set_edited_interface
    mdp.MDP.reward = sparse_reward
