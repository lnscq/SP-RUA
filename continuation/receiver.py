"""Inspect a blind receiving surface while carrying. Never reset the supporting feet or open the hand."""

import numpy as np

from s2b.experience import feet, measure, recover
from s2b.experience.hardware import frame
from s2b.locoman.motion import Path, wrap
from s2b.model import DT
from s2b.onboard.intent import LOCATE, box_schema
from s2b.onboard.skills import neutral
from s2b.onboard.vision import View, pixel_box
from s2b.replan.scene import Session

from . import bridge


def needs_view(p, shape):
    if not isinstance(p, recover.Recovery) or p.stopped or p.f.get("role") != "drop":
        return False
    f = p.f
    if f.get("goal_box") is None:
        return False
    x, y, r, b = f["goal_box"]
    h, w = shape[:2]
    return bool(f.get("receiver", {}).get("closed") or min(x, y, w - r, h - b) < 3)


def loaded_path(cmd, i):
    """Seed a Path at the last commanded stance with identical O6 setpoints."""
    p = Path(neutral())
    anchor = bridge.Frame.stance(cmd.ref[i], p.base)
    p.xy = anchor.origin[:2].copy()
    p.yaw = anchor.yaw
    p.current = cmd.ref[i].copy()
    p.f = cmd.fingers[i].copy()
    p.h = cmd.hold[i]
    p.refs = [p.current[None]]
    p.fs = [p.f[None]]
    p.hs = [np.asarray([p.h])]
    return p


def turn(cmd, i, odom, policy, horizon):
    measured = bridge.require_support(cmd, i, odom)
    f = policy.f
    if recover.signal(policy.samples)[0] != "loaded":
        raise ValueError("no confirmed load")
    p = loaded_path(cmd, i)
    goal = measured.local(f["goal"])
    dist = np.linalg.norm(goal[:2])
    if not np.isfinite(goal).all() or not 0.26 < dist < 1.16:
        raise ValueError("receiver too close or too far to turn")
    side = policy.s
    near = np.clip(0.65 - dist, 0.0, 0.15)
    direction = np.arctan2(goal[1], goal[0])
    retreat = np.r_[-0.062, 0.0, 0.0] - near * frame(direction)[0]
    goal -= retreat
    angle = float(wrap(np.arctan2(goal[1], goal[0]) - side * 0.085))
    if abs(angle) > 2.42:
        raise ValueError("turn needs a new approach")
    u, v = frame(p.yaw)
    # Keep the held object beside the torso. The camera needs a clear view of the floor.
    grip = np.r_[p.xy, 0.0] + 0.257 * u + side * 0.315 * v
    grip[2] = np.clip(max(0.96, f["support"] + 0.5 * f["height"] + 0.08), 0.96, 1.24)
    p.pose(
        "protect",
        1.05,
        body=[0, 0, 0.005, 5, 0],
        **{("left", "right")[policy.h]: [*grip, 0, 1, np.degrees(p.yaw)]},
    )
    end = p.xy + retreat[0] * u[:2] + retreat[1] * v[:2]
    n = max(3, int(np.ceil(max(abs(angle) / 0.293, np.linalg.norm(retreat) / 0.085))) + 1)
    p.walk(
        "orient",
        [*end, np.degrees(p.yaw + angle)],
        steps=n,
        period=0.54,
        rise=0.044,
        lead="left" if angle > 0 else "right",
        tau=0.253,
        arms="fixed",
    )
    ids = []
    pitch = float(np.clip(np.degrees(np.arctan2(1.24 - goal[2], np.linalg.norm(goal[:2]))) - 44, 3, 17))
    for name, sign, seconds in (("aim", 0, 0.64), ("left", -1, 0.72), ("right", 1, 1.08)):
        p.pose(name, seconds, body=[0, 0.012 * sign, 0.01, pitch, 0, sign * 10])
        p.wait(name + "_rest", 0.18)
        ids.append(p.ticks)
    p.pose("upright", 0.74, body=[0, 0, 0.01, pitch, 0])
    p.wait("steady", 0.30)
    tail = p.finish()
    if not np.all(tail.fingers == cmd.fingers[i]):
        raise ValueError("loaded turn altered a digit")
    if horizon - i - len(tail.ref) < 265:
        raise ValueError("insufficient time to inspect and release")
    motion = bridge.attach(cmd, i, tail, horizon, "loaded")
    after = bridge.Frame(measured.world(retreat), measured.yaw + angle)
    return motion, ids, after, {"turn_rad": angle, "seconds": round(p.ticks * DT, 2)}


def locate(scan, nscan, feature):
    session = Session(scan, 0, nscan)
    queries = {
        "receiver": "the receptacle for the item in this instruction: " + scan.planner.instruction,
        "pedal": "only a short separate foot-operated pad protruding at the visible base of that receptacle, null if absent",
    }
    boxes = session.ask(
        "receptacle",
        session.rgb,
        LOCATE + " Do not include the held item or robot feet in the boxes.",
        queries,
        box_schema(queries),
    )
    view = View(scan.dest)
    info = {"boxes": boxes}
    try:
        b = pixel_box(boxes["receiver"], view.rgb.shape)
        cover = measure.plane(view, b, feature["support"])
        info["surface"] = cover
    except measure.FAILURES as e:
        info["no_surface"] = str(e)
    try:
        pad = feet.locate(view, "tread", {"box": boxes["pedal"]}, [])
        info["pad"] = pad
    except measure.FAILURES as e:
        info["no_pad"] = str(e)
    return info
