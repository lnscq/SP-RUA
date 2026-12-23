"""Plan loaded motion from a measured two-palm contact and the receiving plane."""

import numpy as np

from s2b.curves import smooth
from s2b.experience import enclose
from s2b.experience.coupling import at


def pair_contact(cmd, i, policy, odom):
    if not isinstance(policy, enclose.Enclose) or policy.k["style"] != "clamp":
        return None
    f = policy.f
    if "raise_clear" not in cmd.phases or f.get("role") != "place":
        return None
    if f["goal"][2] <= f["support"] or i != at(cmd, "grasp"):
        return None
    palms = enclose.hands(odom.poses, False)
    return palms.copy() if np.isfinite(palms).all() else None


def approach_plane(cmd, i, p, odom, grip):
    """Limit excess height of the common hand centre. Preserve the full inter-palm vector."""
    if grip is None or not isinstance(p, enclose.Enclose) or i != at(cmd, "steady"):
        return None
    if not getattr(p, "locked", False) or "raise_clear" not in cmd.phases:
        return None
    f = p.f
    palms = enclose.hands(odom.poses, False)
    separation = np.linalg.norm(palms[0] - palms[1])
    initial = np.linalg.norm(grip[0] - grip[1])
    if (
        not np.isfinite(palms).all()
        or not 0.71 * initial < separation < 1.23 * initial
        or abs(palms[0, 2] - palms[1, 2]) > 0.19 * separation
    ):
        return None
    # Height of the likely contact on the side wall, checked against the observed wall.
    held = float(grip[:, 2].mean() - f["support"])
    if held < 0.022 or held > f["height"] + 0.028:
        return None
    rise, walk, over, rest = (at(cmd, k) for k in ("raise_clear", "transport", "over", "position"))
    if not i < rise < walk < over < rest or rise - i < 40 or walk - rise < 90:
        return None
    centre = enclose.hands(cmd.ref[[i, rise, walk, over, rest]], False).mean(axis=1)[:, 2]
    if centre[1] - centre[0] < 0.11:
        return None
    # Compression during the first preload can put the measured palms above the
    # actual side contact. Use the lower, planned contact in this case.
    planned = enclose.hands(cmd.ref[at(cmd, "grasp")], False)[:, 2].mean() - f["support"]
    held = float(np.clip(held, planned - 0.026, planned + 0.004))
    clearance = np.clip(0.058 * min(f["width"], f["depth"]), 0.016, 0.025)
    target = f["goal"][2] + held + clearance
    corrections = np.clip(centre[1:4] - target, 0, 0.115)
    if corrections[0] < 0.015:
        return None
    t = np.arange(i, len(cmd.ref))
    dz = np.zeros(len(t))
    for a, b, change in zip(
        (i, rise, walk, over), (rise, walk, over, rest), np.diff(np.r_[0, corrections, 0]), strict=True
    ):
        dz += change * smooth((t - a) / (b - a))
    cmd.ref[i:rest, 2:4, 2] -= dz[: rest - i, None]
    # Keep the rising box clear of the leading table edge. Then slide it
    # across the plane with both hands during the first loaded steps.
    forward = (np.asarray(f["goal"]) - f["center"])[:2]
    distance = float(np.linalg.norm(forward))
    forward /= max(0.01, distance)
    span = min(0.135, 0.35 * f["depth"], 0.30 * distance)
    if distance > 0.5 * f["depth"]:
        t = np.arange(i, walk)
        retract = (
            min(0.044, 0.11 * f["depth"]) * smooth((t - i) / (rise - i)) * smooth((rise + 14 - t) / 36)
        )
        slide = smooth((t - rise + 6) / 67) * smooth((walk - t) / (walk - rise - 55))
        shift = forward * (span * slide - retract)[:, None]
        cmd.ref[i:walk, 2:4, :2] += shift[:, None, :]
        cmd.ref[i:walk, :2, :2] += shift[:, None, :] * 0.22
        cmd.ref[i:walk, 2:4, 2] -= slide[:, None] * 0.76 * clearance
        # Once the load is over the surface there is no lip left to cross.
        # Blend the residual clearance out before final arm extension.
        t = np.arange(rise, rest)
        seat = smooth((t - rise - 40) / max(30, walk - rise - 62)) * smooth((rest - t) / (rest - over))
        cmd.ref[rise:rest, 2:4, 2] -= seat[:, None] * min(0.040, clearance + 0.047 * f["depth"])
    cmd.check(12)
    return {
        "event": "common_carry_height",
        "tick": i,
        "until": walk,
        "contact_m": held,
        "reduction_m": float(corrections[0]),
        "clearance_m": float(clearance),
    }
