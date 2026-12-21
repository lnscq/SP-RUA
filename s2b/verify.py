"""Physics diagnostics and non-executable, declarative verification rules."""

from dataclasses import replace
from operator import gt, ge, lt, le
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .curves import LIMITS, rot, smooth
from .model import DT, SUBSTEPS


def _angles(q):
    return np.rad2deg(np.arccos(np.clip(rot(q).as_matrix()[:, 2, 2], -1.0, 1.0)))


def tracking(o):
    pose, ref = o["actual"], o["ref"]
    p = np.linalg.norm(pose[:, :, :3] - ref[:, :, :3], axis=2)
    dot = np.abs(np.sum(pose[:, :, 3:] * ref[:, :, 3:], axis=-1))
    angle = np.rad2deg(2 * np.arccos(dot.clip(0.0, 1.0)))
    return p, angle


def common(o):
    pos, ang = tracking(o)
    tilt = _angles(o["actual"][:, 0, 3:])
    vel = np.linalg.norm(np.diff(o["ref"][:, :, :3], axis=0), axis=2) / DT
    return dict(
        duration_s=o["time"][-1],
        min_pelvis_z_m=o["actual"][:, 0, 2].min(),
        peak_pelvis_tilt_deg=tilt.max(),
        max_depth_m=o["depth"].max(),
        unexpected_contact_ticks=int(o["bad_contact"].sum()),
        com_margin_min_m=o["com_margin"].min(),
        speed_ratio=(vel / LIMITS).max(),
        wrist_mean_error_m=pos[:, 2:4].mean(),
        wrist_peak_error_m=pos[:, 2:4].max(),
        wrist_mean_angle_deg=ang[:, 2:4].mean(),
        feet_peak_error_m=pos[:, 4:].max(),
    )


def lift_metrics(o, cmd, spec):
    obj = o["object"]
    body = spec["scene"]["objects"][spec["target"]]
    rt = rot(obj[:, 3:]).as_matrix()
    upright = rt[:, 2, 2]
    a = int(np.ceil(cmd.phases["lift"][0] / DT - 1e-8))
    first = a * SUBSTEPS
    tail = round(spec["goal"]["hold_seconds"] / DT)
    last = tail * SUBSTEPS
    local = np.einsum("nji,nkj->nki", rt, o["palm"] - obj[:, None, :3])
    slip = np.linalg.norm((local[a:] - local[a])[:, :, [0, 2]], axis=2)
    height = obj[:, 2] - obj[0, 2]
    contact = o["normal"][first:]
    end_lift = height[-10:].mean()
    supported = np.flatnonzero(o["support"])
    nfree = len(o["support"]) - (supported[-1] + 1 if len(supported) else 0)
    force = o["force"][-last:, :, 2].sum(axis=1).mean()
    side = np.sign(rot(obj[:, 3:]).as_rotvec()[upright.argmin(), 1])
    result = common(o)
    result.update(
        final_lift_m=end_lift,
        peak_lift_m=height.max(),
        min_held_lift_m=height[-tail - 1 :].min(),
        lift_error_m=abs(spec["goal"]["lift"] - end_lift),
        steady_range_m=np.ptp(height[-tail - 1 :]),
        upright_min=upright.min(),
        peak_object_tilt_deg=_angles(obj[:, 3:]).max(),
        pitch_sign_at_peak=side,
        tilt_peak_time_s=o["time"][upright.argmin()],
        contact_slip_m=slip.max(),
        contact_slip_left_m=slip[:, 0].max(),
        contact_slip_right_m=slip[:, 1].max(),
        both_contact_fraction=(contact > 0.1).all(axis=1).mean(),
        both_digit_fraction=(o["finger_mask"][first:] != 0).all(axis=1).mean(),
        normal_left_N=contact[:, 0].mean(),
        normal_right_N=contact[:, 1].mean(),
        peak_normal_N=contact.max(),
        max_hand_depth_m=o["hand_depth"].max(),
        hand_vertical_N=force,
        weight_N=body["mass"] * 9.81,
        relative_load_error=abs(force / (body["mass"] * 9.81) - 1),
        clear_of_support_s=nfree * DT / SUBSTEPS,
        xy_drift_m=np.linalg.norm(obj[-1, :2] - obj[0, :2]),
        final_speed_m_s=np.linalg.norm(o["object_velocity"][-1, :3]),
        left_contact_samples=int(o["contacts"][:, 0].sum()),
        right_contact_samples=int(o["contacts"][:, 1].sum()),
    )
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in result.items()}


def lift_rules(goal):
    return [
        ["min_pelvis_z_m", ">", 0.52],
        ["peak_pelvis_tilt_deg", "<", 50.0],
        ["max_depth_m", "<", goal["max_depth"]],
        ["unexpected_contact_ticks", "<=", 0],
        ["com_margin_min_m", ">", 0.0],
        ["feet_peak_error_m", "<", 0.015],
        ["speed_ratio", "<=", 1.00001],
        ["min_held_lift_m", ">=", goal["min_lift"]],
        ["lift_error_m", "<=", goal["tolerance"]],
        ["steady_range_m", "<", 0.01],
        ["upright_min", ">", goal["min_upright"]],
        ["contact_slip_m", "<", goal["max_slip"]],
        ["both_contact_fraction", ">=", 0.995],
        ["both_digit_fraction", ">=", 0.9],
        ["clear_of_support_s", ">=", goal["hold_seconds"]],
        ["relative_load_error", "<", 0.05],
        ["final_speed_m_s", "<", 0.025],
    ]


OPS = {"<": lt, "<=": le, ">": gt, ">=": ge}


def verify(metrics, rules):
    tests = []
    for name, op, limit in rules:
        value = metrics[name]
        if not isinstance(limit, (int, float)) or not np.isfinite(limit):
            raise ValueError(f"bad rule on {name}")
        passed = bool(np.isfinite(value) and OPS[op](value, limit))
        tests.append(dict(metric=name, op=op, limit=limit, measured=value, passed=passed))
    failed = sorted({x["metric"] for x in tests if not x["passed"]})
    return dict(passed=not failed, failed=failed, metrics=metrics, checks=tests)


def evaluate(o, cmd, spec):
    return verify(lift_metrics(o, cmd, spec), lift_rules(spec["goal"]) + spec.get("checks", []))


def ilc_update(base, last, o, spec, kp=0.74, kd=0.042, bound=0.035, sigma=3.5):
    """Eq. 5 for the common translation along z of two loaded wrists.

    Error is measured at the object. The same correction in both hands
    preserves the normal preload. Other degrees of freedom stay unchanged.
    """
    t = base.time
    t0, t1 = base.phases["lift"]
    lift = spec["goal"]["lift"]
    desired = o["object"][0, 2] + lift * smooth((t - t0) / (t1 - t0))
    err = desired - o["object"][:, 2]
    active = smooth((t - t0) / 0.25)
    prev = last.ref[:, 2, 2] - base.ref[:, 2, 2]
    candidate = prev + kp * err + kd * np.gradient(err, DT)
    if spec["scene"].get("robot") == "g1_o6":
        # Low bandwidth on G1 avoids injecting the measured wrist oscillation
        # back into the 50 Hz targets. Hold a constant correction after lifting.
        tail = max(1, min(round(0.45 / DT), int(np.count_nonzero(t >= t1))))
        settled = prev[-tail:].mean() + kp * err[-tail:].mean()
        smooth_target = gaussian_filter1d(candidate, max(10.0, sigma), mode="nearest")
        blend = smooth((t - t0) / min(0.45, t1 - t0))
        finish = smooth((t - t1 + 0.55) / 0.55)
        dz = blend * ((1 - finish) * smooth_target + finish * settled).clip(-bound, bound)
    else:
        dz = active * gaussian_filter1d(candidate, sigma, mode="nearest").clip(-bound, bound)
    ref = base.ref.copy()
    ref[:, 2:4, 2] += dz[:, None]
    stats = {
        **base.stats,
        "max_ilc_correction_m": float(np.abs(dz).max()),
        "ilc_rms_error_before_m": float(np.sqrt(np.mean(err[t >= t0] ** 2))),
    }
    return replace(base, ref=ref, stats=stats)
