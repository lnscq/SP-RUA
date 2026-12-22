"""Frozen V2. The only live inputs are the display packet, calibrated odometry and finger encoders."""

from functools import lru_cache

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.onboard.vision import View
from s2b.rua import client
from s2b.rua.retarget import nearest

from . import (
    carry,
    crouch,
    enclose,
    feet,
    hardware,
    measure,
    paired_skill,
    recover,
    semantics,
    sequence,
)
from .coupling import at


@lru_cache(2)
def library(bank):
    cards = {item["id"]: item for item in read(bank / "lessons.json")}
    skills = read(bank / "options.json")
    for operation, entry in skills.items():
        settings = {}
        for key in entry["lessons"]:
            lesson = cards[key]
            if operation not in lesson["operations"]:
                raise ValueError("unrelated rule")
            settings.update(lesson.get("settings", {}))
        entry["settings"] = settings
    return skills


@lru_cache(2)
def tracks(bank):
    result = read(bank / "tracks.json")
    result["descriptors"] = np.load(bank / "tracks.npy", allow_pickle=False)
    return result


class Runner:
    """Execute a single program. Only sensors up to this control tick can affect it."""

    def __init__(self, cmd, policy=None, anchors=None, *, inhibit=False, log_stages=True):
        cmd.check(12)
        self.cmd = cmd
        self.policy = policy
        self.anchors = anchors or {}
        self.looks = policy.looks if policy else set(self.anchors)
        self.changes = policy.changes if policy else []
        self.inhibit = inhibit
        self.last = -1
        if log_stages:
            self.looks.update(at(cmd, key) for key in cmd.phases)
            self.looks.add(len(cmd.ref) - 1)

    def needs_image(self, i):
        return i > self.last and i in self.looks

    def step(self, i, odom, q, rgb, lens):
        delta = np.zeros((2, 3))
        if i <= self.last:
            return delta.tolist()
        self.last = i
        cmd = self.cmd
        if self.policy:
            begin = len(self.changes)
            self.policy(cmd, i, odom, q, rgb, lens)
            for change in self.changes[begin:]:
                if "delta" in change:
                    d = np.asarray(change["delta"])
                    if d.shape == (2, 3):
                        delta += d
                    elif d.shape == (3,) and change.get("stage") == "level":
                        # Enclose.lower applies the same displacement to both arms.
                        delta[:] += d
                    elif d.shape == (3,):
                        delta[self.policy.h] += d
            if self.inhibit and not self.policy.stopped and i == at(cmd, "position"):
                cmd.fingers[i] = cmd.fingers[at(cmd, "grasp")]
                self.policy.end(cmd, i, "opening_unconfirmed", False)
        elif i in self.anchors:
            delta = client.visual_delta(self.anchors.pop(i), rgb, odom, lens)
            client.adjust(cmd, i, delta)
            self.changes.append(dict(tick=i, event="anchor", delta=delta.tolist()))
        return delta.tolist()


def compile_program(record, bank, memory):
    route = record["route"]
    if route in ("relative", "demonstration"):
        cmd, anchors = client.compile_program(record, bank)
        return Runner(cmd, anchors=anchors, log_stages=False)
    op = record["program"]
    cfg = library(bank)[op]
    if record["lessons"] != cfg["lessons"]:
        raise ValueError("rule mismatch")
    k = cfg["params"]
    if route == "sequence":
        return Runner(*sequence.compile_track(bank, record["skill"], k))
    if route != "contact":
        raise ValueError("unknown route")
    f = record["features"]
    if op in ("pinch", "covered"):
        f = dict(f, reach_class="hand")
        cmd = carry.make(f, k)
        guards = cfg["settings"]
        if guards["retry"]:
            raise ValueError("unsupported retry")
        return Runner(cmd, recover.Recovery(cmd, f, k, guards), inhibit=guards.get("inhibit_release", False))
    if op == "low":
        cmd = crouch.make(f, k)
        return Runner(cmd, crouch.Lower(cmd, f, k))
    if op == "wide":
        f, k = paired_skill.adapt(f, k)
        cmd = enclose.path(f, k)
        return Runner(cmd, enclose.Enclose(cmd, f, k))
    if op in ("tread", "cross"):
        return Runner(feet.command(op, f, k))
    return Runner(hardware.command(op, f, k, memory))


def select(packet, text, sem, moves, prior, bank):
    """Prefer a full relative interaction to an incomplete prefix of a compound task."""
    compound = sequence.request(text, sem, moves) and prior["route"] == "demonstration"
    first = text.lower().startswith(("put ", "place ", "take ", "insert "))
    needs_track = compound and first
    if not needs_track:
        op = feet.foot_request(text, sem, moves)
        if op:
            f = feet.locate(View(packet), op, sem, moves)
        else:
            op, f = measure.perceive(View(packet), text, sem, moves)
        if op:
            return dict(route="contact", program=op, features=f, lessons=library(bank)[op]["lessons"])
        needs_track = compound and "put" in text.lower() and text.lower().startswith(("lift ", "open "))
    if needs_track:
        rgb = np.asarray(Image.open(packet / "rgb_0000.png").convert("RGB"))
        idx, cost = nearest(text, rgb, tracks(bank))
        return dict(
            route="sequence",
            program="sequence",
            skill=idx,
            visual_cost=cost,
            lessons=library(bank)["sequence"]["lessons"],
        )
    return None


def plan(packet, out, memory, bank, baseline=False):
    cmd, anchors, prior = client.plan(packet, out / "baseline", memory, bank)
    result = None
    reason = ""
    if not baseline:
        text = read(packet / "observation.json")["instruction"]
        try:
            sem = semantics.infer(packet, out / "semantic")
            path = out / "baseline/intent.json"
            moves = read(path)["moves"] if path.exists() else []
            result = select(packet, text, sem, moves, prior, bank)
            if result is not None:
                runner = compile_program(result, bank, memory)
        except measure.FAILURES as exc:
            result = None
            reason = str(exc)[:160]
    if result is None:
        result = dict(
            prior, lessons=[] if baseline else library(bank)[prior["route"]]["lessons"], declined=reason
        )
        runner = Runner(cmd, anchors=anchors, log_stages=False)
    result.update(prior=prior["program"], prior_route=prior["route"], baseline=baseline)
    save(out / "decision.json", result)
    return runner, result
