"""Use a single loading rule that continuously adapts crouch, grip depth and support height."""

import numpy as np

from .enclose import contact


def adapt(observation, profile):
    f = dict(observation)
    if "lower" not in profile:
        return f, dict(profile)
    k = dict(profile["upright"])
    # Instantaneous posture varies with reach in body coordinates. No object or task identity.
    z = f["center"][2]
    fraction = float(np.clip((profile["transition"] - z) / 0.23, 0.0, 1.0))
    for name, value in profile["lower"].items():
        k[name] = k.get(name, 0.0) + (value - k.get(name, 0.0)) * fraction
    if profile.get("grip_middle"):
        # Keep tall loads from striking the upper body: press nearer the visible mid-wall,
        # provided there is room above the support for the palm.
        center = contact(f, k["style"])[0]
        depth = z - center[2]
        extra = max(0.0, 0.5 * f["height"] - depth)
        depth += profile["grip_middle"] * extra * float(np.clip((0.63 - z) / 0.18, 0, 1))
        f["contact_ratio"] = float(depth / max(0.025, f["height"]))
    return f, k
