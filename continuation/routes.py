"""Ground several feasible ways of making a contact before asking the agent to choose one."""

import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.experience import carry, hardware, policy, recover
from s2b.experience.coupling import at
from s2b.experience.measure import FAILURES
from s2b.model import DT
from s2b.onboard.reflect import read
from s2b.onboard.vision import View, describe
from s2b.replan.recall import Recall, valid
from s2b.rua.client import relative


@lru_cache(1)
def cards():
    return read(Path(__file__).with_name("cards.json"))["cards"]


def directional(text, sem, moves):
    """A direction or a surface of travel is not a physical receiver."""
    first = moves[0] if moves else {}
    words = text.casefold()
    if sem.get("contact") != "kick" and first.get("action") != "kick":
        return False
    if not re.search(r"\b(forward|forwards|ahead|straight)\b", words):
        return False
    if re.search(r"\b(into|inside|towards?|through|onto|to|between|past|over|at)\b", words):
        return False
    modifiers = {
        "the",
        "a",
        "an",
        "floor",
        "ground",
        "forward",
        "forwards",
        "straight",
        "ahead",
        "in",
        "front",
        "of",
        "it",
        "on",
        "along",
        "direction",
        "surface",
        "none",
        "null",
    }
    for label in (first.get("destination"), sem.get("receiver")):
        if label and set(re.findall(r"[a-z]+", label.casefold())) - modifiers:
            return False
    return True


def panel_request(text, sem, moves):
    first = moves[0] if moves else {}
    return bool(
        re.search(r"\bpush\b", text.lower())
        and not re.search(
            r"\b(then|press|close|shut|lift|grasp|place|put|and|into|through)\b", text.lower()
        )
        and (first.get("action") == "push" or sem.get("contact") == "swing")
        and (valid(first.get("box")) or valid(sem.get("box")))
    )


def acquire(record, bank, params, technique):
    rec = deepcopy(record)
    op = rec["program"]
    if op != "pinch":
        raise ValueError("no independent guarded grasp")
    f = dict(rec["features"], reach_class="hand")
    cmd = carry.make(f, params)
    guards = policy.library(bank)[op]["settings"]
    runner = policy.Runner(
        cmd, recover.Recovery(cmd, f, params, guards), inhibit=guards.get("inhibit_release", False)
    )
    rec["technique"] = technique
    rec["enclosure"] = params
    if not params.get("delay"):
        # Review the grip at the start of the coordinated descent, before O6 starts to open.
        release_index = release_start(cmd, runner.policy.h)
        if release_index <= at(cmd, "transport"):
            raise ValueError("release before reaching the destination")
        rec["review_release_early"] = True
    return runner, rec


def release_start(cmd, hand):
    begin = at(cmd, "transport")
    digits = cmd.fingers[begin:, hand * 6 : hand * 6 + 6]
    opened = np.flatnonzero((digits[:, 2:].mean(axis=1) < 0.60) | (digits[:, 0] < 0.12))
    if not len(opened):
        raise ValueError("no identifiable release")
    return begin + int(opened[0])


@dataclass
class Candidate:
    desc: str
    runner: policy.Runner
    record: dict
    info: dict


class Opening:
    def __init__(self, ctrl, packet, source):
        self.ctrl = ctrl
        self.packet = packet
        self.text = ctrl.planner.instruction
        self.source = source
        self.options = {}
        self.rejected = {}
        self.observed = {}

    def add(self, name, desc, runner, rec, **extra):
        cmd = runner.cmd
        cmd.check(12)
        if len(cmd.ref) > self.ctrl.horizon:
            raise ValueError("insufficient time after scan")
        if np.max(np.linalg.norm(np.diff(cmd.ref[:, 0, :3], axis=0), axis=1)) > 1.65 * DT:
            raise ValueError("root displacement rate")
        if np.min(cmd.ref[:, 0, 2]) < 0.37:
            raise ValueError("unsupported torso height")
        info = {"program": rec["program"], "seconds": round((len(cmd.ref) - 1) * DT, 2), **extra}
        self.options[name] = Candidate(desc, runner, rec, info)

    def offer(self, name, desc, compile, **extra):
        try:
            self.add(name, desc, *compile(), **extra)
        except FAILURES as exc:
            self.rejected[name] = str(exc)[:112]

    def moving_contact(self, sem, moves, strike):
        v = View(self.packet)
        if strike:
            f = hardware.sense(v, "strike", sem, moves)
            rec = {
                "program": "strike",
                "route": "contact",
                "features": f,
                "lessons": policy.library(self.ctrl.bank)["strike"]["lessons"],
            }
        else:
            box = (moves[0].get("box") if moves else None) or sem.get("box")
            probe = {"moves": [{"box": box, "goal": None, "tool": "both", "action": "push"}]}
            features, weights = relative(describe(v, probe), self.text, self.ctrl.memory)
            if len(features) != 1 or features[0]["action"] != "push":
                raise ValueError("not a surface push")
            rec = {
                "program": "push",
                "route": "relative",
                "features": features,
                "weights": weights,
                "lessons": ["prior"],
            }
        return policy.compile_program(rec, self.ctrl.bank, self.ctrl.memory), rec

    def pinches(self, rec):
        f = rec["features"]
        c, g = (np.array(f[k]) for k in ("center", "goal"))
        w, h = f["width"], f["height"]
        self.observed.update(
            width_mm=round(1000 * w),
            height_mm=round(1000 * h),
            support_change_mm=round(1000 * (g[2] - f["support"])),
            transfer_mm=round(1000 * np.linalg.norm((g - c)[:2])),
            receiver="level surface" if f["role"] == "level" else "open receiver",
        )

        def alternative(name, desc, k):
            self.offer(name, desc, lambda: acquire(rec, self.ctrl.bank, k, name))

        if f["role"] == "level":
            alternative(
                "uncage",
                "Change the finger approach, then coordinate opening and slow descent above a receiving surface. Use for a supported set-down.",
                cards()["uncage"]["params"],
            )
        if f["role"] == "drop" or w > 0.07:
            alternative(
                "enclose",
                "Refine finger placement before closure and delay opening during transport. Use for a long carry or a narrow grip.",
                cards()["enclose"]["params"],
            )
        if w > 0.076:
            extra = min(0.022, 0.5 * (w - 0.076))
            params = dict(
                policy.library(self.ctrl.bank)["pinch"]["params"],
                dx=extra,
                dy=extra,
                grip_x=-extra,
                grip_y=0.003 + 1.4 * extra,
                lat_cap=0.04,
                fine=0.52,
                thumb=0.055,
                grip=0.06,
                dwell=2.66,
                search=0.048,
            )
            alternative(
                "wide_contact",
                "Leave more thumb clearance around a broad item and allow the fingers to settle before lifting.",
                params,
            )

    def build(self):
        rec = self.ctrl.record
        if rec["program"] == "pinch":
            self.pinches(rec)
        elif rec["route"] != "sequence":
            spec = self.source / "semantic/semantic.json"
            intents = self.source / "baseline/intent.json"
            sem = read(spec) if spec.exists() else {}
            moves = read(intents)["moves"] if intents.exists() else []
            if rec["program"] != "strike" and directional(self.text, sem, moves):
                self.observed["direction_only"] = True
                self.offer(
                    "direct_strike",
                    "Kick along the indicated direction. The support surface is not a receiving goal.",
                    lambda: self.moving_contact(sem, moves, True),
                )
            if rec["program"] not in ("push", "press") and panel_request(self.text, sem, moves):
                self.offer(
                    "push_panel",
                    "Reach the visible panel and push with both palms using its measured surface orientation.",
                    lambda: self.moving_contact(sem, moves, False),
                )
        if not self.options:
            return
        if "direct_strike" in self.options and rec["program"] == "kick":
            self.rejected["begin"] = "no physical receiver in instruction"
        else:
            desc = {
                "pinch": "Standard visual pinch with a delayed release. Use for a compact nearby transfer.",
                "imitate": "Track a previously observed full movement. Its original geometry may differ.",
            }.get(rec["program"], f"Use the original {rec['program']} movement.")
            self.offer(
                "delayed_pinch" if rec["program"] == "pinch" else "original_route",
                desc,
                lambda: (self.ctrl.base, rec),
            )

    def advise(self):
        from . import effect

        if self.ctrl.record["program"] != "pinch" or len(self.options) < 2:
            return
        weights = effect.load()
        ok, distance = effect.coverage(effect.envelope(self.ctrl.record["features"]), weights["atlas"])
        self.observed["familiar_geometry"] = ok
        self.observed["second_neighbor_distance"] = round(distance, 3) if distance is not None else None
        if not ok:
            return
        estimates, preferred = effect.forecast(self.options, self.ctrl.start_pose, weights)
        for name, values in estimates.items():
            self.options[name].info["prediction"] = values
        if preferred is not None:
            self.observed["suggested_contact"] = preferred

    def dispatch(self, dest):
        if not self.options:
            return False
        if self.ctrl.variant == "learned":
            self.advise()
        choices = {k: v.desc for k, v in self.options.items()}
        evidence = {
            "measured": self.observed,
            "compiled": {k: v.info for k, v in self.options.items()},
            "rejected": self.rejected,
        }
        save(dest / "candidates.json", evidence)
        rgb = np.asarray(Image.open(self.packet / "rgb_0000.png").convert("RGB"))
        ans = self.ctrl.planner.propose(
            0,
            rgb,
            (
                "Use suggested_contact when compatible with your view. It estimates contact quality from similar sensor data, not completion. "
                if "suggested_contact" in self.observed
                else ""
            )
            + "Plan ordered subgoals and select the first physically appropriate compiled technique. "
            "For a level surface, coordinate opening with descent. For a broad object allow room for the thumb. For a long carry refine closure. Use a standard delayed pinch for a compact short drop. Pick a feasible route from the image and measured geometry.",
            choices,
            evidence,
        )
        chosen = self.options[ans["action"]]
        self.ctrl.base, self.ctrl.record = chosen.runner, chosen.record
        save(dest / "first_skill.json", chosen.record)
        self.ctrl.planner.commit(ans["action"], chosen.info)
        self.ctrl.recall = Recall.opening(self.packet, self.source)
        return True
