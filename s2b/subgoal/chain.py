"""Join independent skills through a physical retreat, a fresh camera scan and new grounding."""

import hashlib
import json
from copy import deepcopy

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.curves import smooth
from s2b.experience import hardware, policy, semantics
from s2b.experience.coupling import at
from s2b.experience.measure import FAILURES
from s2b.locoman.motion import linpose
from s2b.onboard.intent import LOCATE, box_schema
from s2b.onboard.reflect import read
from s2b.onboard.vision import View
from s2b.rua.client import request
from s2b.rua.episode import scan_cmd
from s2b.sim import Command

from . import motion


def instruction_key(text):
    """Ignore punctuation, articles and case when checking for blind repeats."""
    import re

    return tuple(k for k in re.findall(r"\w+", text.casefold()) if k not in ("the", "a", "an"))


def segment(prefix, suffix, offset, name):
    """Concatenate references at a physically common configuration, without resetting odometry."""
    if np.max(np.linalg.norm(prefix.ref[-1, :, :3] - suffix.ref[0, :, :3], axis=1)) > 0.008:
        raise ValueError("incompatible reference origins")
    if np.min(abs((prefix.ref[-1, :, 3:] * suffix.ref[0, :, 3:]).sum(1))) < 0.998:
        raise ValueError("incompatible reference angles")
    if offset != len(prefix.ref) - 1:
        raise ValueError("discontinuous skill clock")
    old = {name + "_" + k: v for k, v in prefix.phases.items()}
    phases = {k: [(offset + round(t * 50)) / 50 for t in span] for k, span in suffix.phases.items()}
    out = Command(
        *(np.concatenate((getattr(prefix, k), getattr(suffix, k)[1:])) for k in ("ref", "fingers", "hold")),
        {**old, **phases},
    )
    out.check(12)
    return out


def retreat(cmd, start):
    """Clear the used hand, then walk back over the original footsteps and acquire active stereo."""
    a = at(cmd, "approach")
    if a <= start or not motion.stable(cmd, len(cmd.ref) - 1) or not motion.stable(cmd, a):
        raise ValueError("no stable reverse approach")
    if np.max(abs(cmd.ref[-1, 4:, :3] - cmd.ref[a, 4:, :3])) > 0.01:
        raise ValueError("stance changed since approach")
    samples = cmd.ref[a - 1 : start - 1 : -1] if start else cmd.ref[a - 1 :: -1]
    last = cmd.ref[-1]
    ready = cmd.ref[a]
    elbow = last.copy()
    # Retreat both wrists toward the body before straightening up. Never pull
    # anything backwards with a closed fist.
    elbow[2:4, :2] = last[2:4, :2] * 0.53 + ready[2:4, :2] * 0.47
    elbow[2:4, 2] = np.maximum(last[2:4, 2], ready[2:4, 2]) + 0.055
    arms = linpose(last, elbow, smooth(np.linspace(0, 1, 61)))
    body = linpose(elbow, ready, smooth(np.linspace(0, 1, 96)))[1:]
    ref = np.concatenate([arms, body, samples])
    digits = cmd.fingers[-1] * (1.0 - smooth(np.clip(np.arange(len(ref)) / 80, 0, 1)))[:, None]
    depart = Command(
        ref, digits, np.zeros(len(ref)), {"clear_arms": [0, 3.1], "retrace": [3.1, (len(ref) - 1) / 50]}
    )
    depart.check(12)
    # scan_cmd() caches the same Command across episodes. Reconcile only a private copy.
    scan, ids = deepcopy(scan_cmd())
    # Later skills start from the tucked end of a scan. Undo that small wrist
    # discrepancy while the feet are still planted before starting a new scan.
    reconcile(depart, scan)
    return segment(depart, scan, len(depart.ref) - 1, "back"), len(depart.ref) - 1, ids


def reconcile(old, new):
    # Active stereo can finish with the wrists slightly tucked in. Ease the
    # mismatch away over the first 0.6 s of the double-support walking pad.
    # Never compensate for a body or foot mismatch by translating the scene.
    difference = old.ref[-1, 2:4, :3] - new.ref[0, 2:4, :3]
    n = 30
    if (
        np.max(np.linalg.norm(difference, axis=1)) > 0.055
        or len(new.ref) <= n
        or not np.allclose(new.ref[: n + 1, 4:, :3], new.ref[0, 4:, :3], atol=0.001)
    ):
        raise ValueError("no stationary transition for wrist alignment")
    mix = 1.0 - smooth(np.linspace(0.0, 1.0, n + 1))
    mix[0], mix[-1] = 1.0, 0.0
    new.ref[: n + 1, 2:4, :3] += mix[:, None, None] * difference
    # Keep the next independent skill's initial finger requests continuous.
    new.fingers[: n + 1] += mix[:, None] * (old.fingers[-1] - new.fingers[0])


def append(base, next_runner, i, tag):
    if next_runner.anchors:
        raise ValueError("not a grounded contact program")
    new = next_runner.cmd
    reconcile(base.cmd, new)
    next_runner.cmd = segment(base.cmd, new, i, tag)
    looks = {k + i for k in next_runner.looks}
    next_runner.looks.clear()
    next_runner.looks.update(looks)
    next_runner.last = i
    return next_runner


def mechanism(packet, op, sem, moves, bank, memory):
    f = hardware.sense(View(packet), op, sem, moves)
    record = {
        "route": "contact",
        "program": op,
        "features": f,
        "lessons": policy.library(bank)[op]["lessons"],
    }
    runner = policy.compile_program(record, bank, memory)
    if op == "swing":
        # A request to open a receiver must not also close it.
        motion.stop(runner.cmd, at(runner.cmd, "open"))
    return runner, record


def opening_candidate(packet, source, moves, bank, memory):
    semantic = source / "semantic/semantic.json"
    if not semantic.is_file():
        return None
    sem = read(semantic)
    first = moves[0].get("action") if moves else None
    if first == "fold_down":
        return None
    if sem.get("contact") == "slide":
        op = "draw"
    elif sem.get("contact") == "swing":
        op = "swing"
    else:
        return None
    try:
        runner, record = mechanism(packet, op, sem, moves, bank, memory)
        return runner, record, sem["target"]
    except FAILURES:
        return None


class Scan:
    def __init__(self, planner, start, ids):
        self.planner = planner
        self.dest = planner.out / f"rescan_{start:04d}"
        self.dest.mkdir(exist_ok=False, parents=True)
        self.replay = planner.replay / self.dest.name if planner.replay else None
        self.samples = {start + j for j in ids}
        self.frames = []

    def capture(self, i, odom, lens, rgb):
        o, a = odom.camera(lens)
        image = f"rgb_{i:04d}.png"
        Image.fromarray(rgb).save(self.dest / image)
        self.frames.append({"t": i / 50, "image": image, "origin": o.tolist(), "axes": a.tolist()})
        if len(self.frames) == 3:
            save(
                self.dest / "observation.json",
                {
                    "intrinsic": lens.K.tolist(),
                    "instruction": self.planner.instruction,
                    "frames": self.frames,
                },
            )

    def ask(self, name, prompt, state, schema):
        folder = self.dest / name
        folder.mkdir()
        image = folder / "image.png"
        image.write_bytes((self.dest / self.frames[0]["image"]).read_bytes())
        meta = {
            "prompt": prompt,
            "input": state,
            "schema": schema,
            "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        }
        save(folder / "context.json", meta)
        if self.replay:
            old = self.replay / name
            if read(old / "context.json") != meta:
                raise AssertionError("grounding replay mismatch")
            return json.loads((old / "raw.txt").read_text())
        return request(prompt, state, image, folder, schema=schema)

    def ground(self, choice, instruction, bank, memory, *, after_access=False):
        if not 1 <= len(instruction.strip()) <= 180:
            raise ValueError("invalid subtask")
        prompt = semantics.PROMPT
        if choice == "local_pick":
            prompt += "\nFocus ONLY on the named object to be physically picked up and the open destination. The contact is lift. If the target is hidden do not guess a mechanism in its place."
        sem = self.ask("intent", prompt, {"instruction": instruction}, semantics.SCHEMA)
        if choice == "local_pick" and sem["contact"] != "lift":
            raise ValueError("unresolved grasp affordance")
        queries = {"target": sem["target"]}
        if choice == "local_pick":
            queries["receiver"] = sem["receiver"]
        boxes = self.ask("boxes", LOCATE, queries, box_schema(queries))
        if not boxes.get("target"):
            raise ValueError("current target not visible")
        sem = dict(sem, box=boxes["target"], goal=boxes.get("receiver"))
        save(self.dest / "semantic.json", sem)
        if choice == "local_pick":
            first = {"action": "carry", "box": sem["box"], "goal": sem["goal"]}
            acquired = motion.visible_drop(self.dest, [first], bank, memory, after_access=after_access)
            if acquired is None:
                raise ValueError("unsupported pickup geometry or closed destination")
            return acquired
        if choice != "open_access" or sem["contact"] not in ("slide", "swing"):
            raise ValueError("unavailable primitive")
        return mechanism(self.dest, "draw" if sem["contact"] == "slide" else "swing", sem, [], bank, memory)
