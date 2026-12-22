"""Recover from an empty close without resetting the robot, the task, or the running clock."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from s2b.curves import smooth
from s2b.locoman.motion import linpose

from .coupling import at
from .sensitivity import Guided, cap, lag

OPEN = 113


def retreat(cmd, i, j, ready, ticks=OPEN):
    """Ease out into a previously traversed, open approach and hold. No contact status is inferred here."""
    t = smooth(np.linspace(0.0, 1.0, ticks + 1))
    poses = linpose(cmd.ref[i], cmd.ref[j], t)[1:]
    cmd.ref = np.concatenate([cmd.ref[: i + 1], poses])
    cmd.fingers = np.concatenate([cmd.fingers[: i + 1], np.repeat(ready[None], ticks, 0)])
    cmd.hold = np.r_[cmd.hold[: i + 1], np.zeros(ticks)]


def stopped(cmd, i):
    cmd.phases = {n: [a, min(b, i / 50)] for n, (a, b) in cmd.phases.items() if a < i / 50}
    cmd.phases["safe_wait"] = [i / 50, (len(cmd.ref) - 1) / 50]


def restart(cmd, i):
    """Insert one withdraw–observe–reclose sequence after the trial lift. Preserve the prefix verbatim."""
    j = at(cmd, "inspect")
    ready = cmd.fingers[j].copy()
    rest = (cmd.ref[j + 1 :], cmd.fingers[j + 1 :], cmd.hold[j + 1 :])
    retreat(cmd, i, j, ready)
    cmd.ref = np.concatenate([cmd.ref, rest[0]])
    cmd.fingers = np.concatenate([cmd.fingers, rest[1]])
    cmd.hold = np.concatenate([cmd.hold, rest[2]])
    d = i + OPEN - j
    history = {}
    new = {}
    for name, (a, b) in cmd.phases.items():
        if round(50 * b) <= i:
            history["first_" + name if round(50 * b) >= j else name] = [a, b]
        if round(50 * a) >= j:
            new[name] = [(round(50 * a) + d) / 50, (round(50 * b) + d) / 50]
    history["inspect"] = [i / 50, (i + OPEN) / 50]
    cmd.phases = {**history, **new}
    cmd.check(12)


def signal(samples):
    x = np.asarray(samples)
    if len(x) < 8:
        return "unknown", 0.0
    level = float(np.median(x))
    # Settled fingers that follow the closed command freely indicate no sustained obstruction.
    if np.quantile(x, 0.8) < 0.0015:
        return "empty", level
    if np.quantile(x, 0.2) > 0.005:
        return "loaded", level
    return "unknown", level


class Recovery(Guided):
    def __init__(self, cmd, f, params, options):
        super().__init__(cmd, f, params)
        self.options = options
        self.retry = False
        self.stopped = False
        self.samples = deque(maxlen=14)
        self.first_retry = None
        self.last = -1
        self.observe(cmd)

    def observe(self, cmd):
        self.looks.update(
            at(cmd, key)
            for key in ("surround", "grasp", "lift", "transport", "position", "release", "observe")
            if key in cmd.phases
        )
        self.looks.add(at(cmd, "inspect"))
        self.looks.add(at(cmd, "observe") - 15)

    def end(self, cmd, i, reason, withdraw):
        if withdraw:
            j = at(cmd, "inspect")
            retreat(cmd, i, j, cmd.fingers[j].copy())
        else:
            cmd.ref = cmd.ref[: i + 1]
            cmd.fingers = cmd.fingers[: i + 1]
            cmd.hold = cmd.hold[: i + 1]
        self.stopped = True
        stopped(cmd, i)
        self.changes.append(dict(tick=i, event="stop", reason=reason))

    def confirm(self, cmd, i, odom, rgb, lens):
        new = self.proposal(odom, lens, rgb)
        first = self.first_retry
        agree = bool(
            first
            and new
            and min(first["score"], new["score"]) >= self.options.get("confidence", 0.51)
            and np.linalg.norm(np.subtract(first["center"], new["center"])) < 0.026
        )
        self.changes.append(dict(tick=i, event="recheck", accepted=agree, first=first, second=new))
        if not agree:
            self.end(cmd, i, "occluded_or_displaced", False)
            return
        target = 0.42 * np.array(first["center"]) + 0.58 * np.array(new["center"])
        move = target - self.missed_at
        wr = odom.poses[2 + self.h]
        rot = Rotation.from_quat(wr[3:], scalar_first=True)
        # If the centre estimate has barely changed, vary the grasp inside the measured envelope.
        # Keep the fingertips above the supporting surface and step inward by at most a fraction of the radius.
        radius = 0.5 * self.f["width"]
        bias = rot.apply([radius * self.options["forward"], -self.s * radius * self.options["inward"], 0.0])
        bias[2] += self.options["height"] * min(0.025, 0.22 * self.f["height"])
        delta = cap(0.62 * move + bias, 0.053)
        delta[2] = np.clip(delta[2], -min(0.024, 0.21 * self.f["height"]), 0.03)
        self.shift(cmd, i, at(cmd, "surround"), delta)
        self.target = target
        self.changes.append(
            dict(tick=i, event="reacquire", rediscovered=target.tolist(), delta=delta.tolist())
        )

    def __call__(self, cmd, i, odom, q, rgb, lens):
        if self.stopped or i <= self.last:
            return
        self.last = i
        self.samples.append(lag(q, cmd.fingers[i], self.h))
        if self.retry and i == at(cmd, "inspect") - 13:
            self.first_retry = self.proposal(odom, lens, rgb)
        if self.retry and i == at(cmd, "inspect"):
            self.confirm(cmd, i, odom, rgb, lens)
            return
        super().__call__(cmd, i, odom, q, rgb, lens)
        if i == at(cmd, "grasp"):
            wr = odom.poses[2 + self.h]
            self.missed_at = wr[:3] + Rotation.from_quat(wr[3:], scalar_first=True).apply(self.offset())
        if i not in [at(cmd, "lift"), at(cmd, "transport")]:
            return
        state, level = signal(self.samples)
        phase = "lift" if i == at(cmd, "lift") else "transport"
        self.changes.append(
            dict(tick=i, event="retention", phase=phase, state=state, load=level, retry=self.retry)
        )
        if state != "empty":
            return
        if phase == "transport":
            # Continue the planned safe release/clearance without any extra pushing or regrasp.
            self.changes.append(dict(tick=i, event="no_reach_back", reason="lost_during_transport"))
        elif self.retry or not self.options.get("retry", True):
            self.end(cmd, i, "empty_after_lift", True)
        else:
            self.retry = True
            restart(cmd, i)
            self.observe(cmd)
            self.looks.add(at(cmd, "inspect") - 13)
            self.changes.append(dict(tick=i, event="withdraw_reobserve", shifted_lift=at(cmd, "lift")))
