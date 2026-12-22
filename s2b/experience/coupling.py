"""Actuator-aware approach, closing, loading and release on a relative contact program."""

import numpy as np

from s2b.model import DT
from s2b.sim import Command


def at(cmd, name, start=False):
    return round(cmd.phases[name][0 if start else 1] / DT)


def stretch(cmd, holds):
    """Insert a dwell at the end of each named phase."""
    n = len(cmd.ref)
    counts = np.ones(n, dtype=int)
    phases = {}
    total = 0
    for name, (a, b) in cmd.phases.items():
        extra = round(holds.get(name, 0) / DT)
        counts[round(b / DT)] += extra
        phases[name] = [(round(a / DT) + total) * DT, (round(b / DT) + total + extra) * DT]
        total += extra
    idx = np.repeat(np.arange(n), counts)
    return Command(cmd.ref[idx], cmd.fingers[idx], cmd.hold[idx], phases)


def active_hand(cmd):
    return int(np.argmax(cmd.fingers[at(cmd, "grasp")].reshape(2, 6)[:, 2:].mean(1)))


def timing(cmd, early=1, opposition=1.20, grasp_time=2.48, release_time=2.42):
    """The geared O6 cannot instantly produce the reference posture. Start opposing on approach."""
    h = active_hand(cmd)
    hand = slice(h * 6, h * 6 + 6)

    def extra(name, target):
        a, b = cmd.phases[name]
        return max(0, target - (b - a))

    cmd = stretch(cmd, dict(grasp=extra("grasp", grasp_time), release=extra("release", release_time)))
    # The original trajectory supplies the shape, while settling and opening
    # start at their phase boundaries to reduce the command/encoder delay.
    close = at(cmd, "grasp", True)
    release = at(cmd, "release", True)
    ready = cmd.fingers[close, hand].copy()
    grip = cmd.fingers[at(cmd, "grasp"), hand].copy()
    cmd.fingers[close:release, hand] = grip
    cmd.fingers[release:, hand] = ready
    if early:
        cmd.fingers[:, h * 6 + 1] = opposition
    cmd.check(12)
    return cmd


def response(cmd, feedback):
    """Graded evidence of grasp retention from slow finger motion under a steady command."""
    j = active_hand(cmd)
    a = slice(6 * j, 6 * j + 6)
    q = feedback["fingers"][:, a]
    want = feedback["requests"][:, a]
    delta = want - q
    out = {}
    for name in ("grasp", "lift", "transport", "position", "release"):
        k = at(cmd, name)
        readings = delta[k - 14 : k + 1]
        median = np.median(readings, axis=0)
        mismatch = float(np.std(median[2:]) + 0.12 * np.mean(abs(median[2:])))
        out[name] = dict(
            asymmetry=mismatch,
            thumb=float(median[0]),
            opposition=float(median[1]),
            lag=float(np.mean(median[2:])),
            settled=float(np.linalg.norm(q[k] - q[k - 10])),
        )
    return out


def grasp_evidence(data):
    scores = []
    for name in ("lift", "transport", "position"):
        evidence = data[name]
        scores.append(float(np.clip((evidence["asymmetry"] - 0.00035) / 0.0022, 0, 1)))
    return 0.18 * scores[0] + 0.25 * min(scores[:2]) + 0.57 * min(scores)
