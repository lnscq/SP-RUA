"""Fixed intervention on the robot start. Never forwarded to the planner."""

import numpy as np

from s2b.model import World

from .scene import definition

# Relative to the initial robot heading. Metres, metres, degrees. These labels
# belong to the equipment side only. No offset is sent to odometry or policy.
PRACTICE = {"home": (0.0, 0.0, 0.0), "near_l": (0.0, 0.015, 1.5), "near_r": (0.0, -0.015, -1.5)}
TEST = {
    "left": (0.0, 0.04, 5.0),
    "right": (0.0, -0.04, -5.0),
    "back": (-0.08, 0.0, 0.0),
    "front": (0.08, 0.0, 0.0),
}
PLACEMENTS = {**PRACTICE, **TEST}


def placed(task, scene, pose="home"):
    spec = definition(task, scene)
    x, y, alpha = PLACEMENTS[pose]
    a = spec["root_yaw"]
    dx = x * np.cos(a) - y * np.sin(a)
    dy = x * np.sin(a) + y * np.cos(a)
    spec["root_xy"] = (np.asarray(spec["root_xy"]) + [dx, dy]).tolist()
    spec["root_yaw"] += float(np.deg2rad(alpha))
    return World(spec)
