"""Bounded VLM skill planner. Its only sensor inputs are camera views and robot-local summaries."""

import hashlib
import time
from pathlib import Path

from PIL import Image

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.rua.client import request

VERBS = (
    "open",
    "acquire",
    "transfer",
    "place",
    "sweep",
    "close",
    "move",
    "operate",
    "verify",
)
VERDICTS = ("achieved", "failed", "uncertain")
START = """You direct a humanoid with dexterous hands. From the instruction and head camera, plan the task as
ordered, physically observable subgoals. Include prerequisites such as opening a closed destination. Separate
acquiring a free object from placing it. If a sliding motion can put an object into an open receiver, 'sweep'
can replace acquire + place. Use specific object names, including spatial qualifiers, and a SHORT visible test of
success per goal. Do not claim hidden items are visible. Choose a listed way to execute the FIRST goal only.
Prefer a local visible pick and drop for a small upright accessible item with a visible open destination.
Never select it for a hidden item or closed receiver. No extra tasks. Use concise English.
The list starts BEFORE any movement. For "open then insert" include open FIRST even if the next skill
already plans to open it. For each pick and drop, include separate acquire AND place goals. An unopened
container needs an open step before inserting. Include an explicit close step if requested."""
REVIEW = """You supervise the next skill of a real humanoid. The TOP image is an earlier head-camera view and
the BOTTOM image is NOW. Camera viewpoint changes with movement. Assess the named check from the images and
robot evidence, not from what was commanded. Name a short concrete visual observation. Choose one offered
action, and output the ordered list of goals STILL needed after this observation, including any unfinished
current goal. Keep all later obligations. Use [] only for a fully verified task. An approach is not a grasp.
A closed fist without sustained resistance is evidence AGAINST holding a picked object. Resistance alone is
not proof. A push, opening or hook need not retain an object. Occlusion or absence is uncertain, never proof of
success. Measured horizontal shifts from calibrated views account for camera motion. If a reliable displaced
match is visible, prefer re-aiming over using the stale location. Do not repeat a failed motion blindly.
When the evidence conflicts, use a fresh look if offered. Prefer a safe continuation for uncertainty if no
new observation is available, but do not intentionally carry an empty hand. Do not mark the entire task
complete based only on a successful intermediate step. No simulator scores are available. Be concise.
First describe what is visible NOW. Then evaluate the CHECK, not the success of planning. An empty grip
on a lift means failed. A measured shift outside reach of the old grasp site invalidates that site even when
the item is still on its original table. Accept an updated measured site if the same item is visible.
Do not skip an unachieved prerequisite. Choose an executable corrective action where possible."""


def obj(**fields):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def enum(items):
    return {"type": "string", "enum": list(items)}


WORD = {"type": "string"}
GOAL = obj(skill=enum(VERBS), target=WORD, effect=WORD)


def schema(choices, opening):
    field = {
        "remaining": {
            "type": "array",
            "items": GOAL,
            "minItems": int(opening),
            "maxItems": 10,
        },
        "action": enum(choices),
    }
    if "local_pick" in choices and "hold" in choices:
        field["directive"] = WORD
    return obj(**field) if opening else obj(observation=WORD, verdict=enum(VERDICTS), **field)


def validate(ans, choices, opening):
    keys = {"action", "remaining"}
    if "local_pick" in choices and "hold" in choices:
        keys.add("directive")
        if (
            not isinstance(ans, dict)
            or not isinstance(ans.get("directive"), str)
            or len(ans["directive"]) > 180
        ):
            raise ValueError("invalid replan directive")
    if not opening:
        keys.update(("verdict", "observation"))
    if not isinstance(ans, dict) or set(ans) != keys or ans["action"] not in choices:
        raise ValueError("invalid decision")
    if not opening and (
        ans["verdict"] not in VERDICTS
        or not isinstance(ans["observation"], str)
        or not 0 < len(ans["observation"].strip()) <= 360
    ):
        raise ValueError("missing evidence")
    goals = ans["remaining"]
    if not isinstance(goals, list) or not int(opening) <= len(goals) <= 10:
        raise ValueError("invalid number of goals")
    for g in goals:
        if (
            not isinstance(g, dict)
            or set(g) != {"skill", "target", "effect"}
            or g["skill"] not in VERBS
            or any(not isinstance(v, str) or not 0 < len(v.strip()) <= 160 for v in g.values())
        ):
            raise ValueError("invalid subgoal")
    return ans


def preserve_pending(previous, current):
    """A scan can reorder work or add a prerequisite, but cannot itself satisfy a goal."""
    result = list(current)
    for g in previous:
        if not any(
            g["skill"] == q["skill"]
            and (set(g["target"].lower().split()) & set(q["target"].lower().split()))
            - {"the", "a", "an", "of", "in", "on"}
            for q in result
        ):
            result.append(g)
    return result[:10]


class Planner:
    def __init__(self, instruction, out, limit, replay=None):
        self.instruction = instruction
        self.out = Path(out)
        self.limit = limit
        self.replay = replay
        self.history = []
        self.initial = []
        self.remaining = []
        self.previous = None
        self.last = -1
        self.issued = None

    def propose(self, tick, rgb, check, choices, evidence):
        if tick <= self.last or self.issued is not None or not choices or tick >= self.limit:
            raise ValueError("decision without a fresh observation or outside budget")
        opening = self.previous is None
        folder = self.out / f"{len(self.history):02d}_{tick:04d}"
        folder.mkdir(parents=True, exist_ok=False)
        now = Image.fromarray(rgb).convert("RGB")
        if opening:
            picture = now
        else:
            picture = Image.new("RGB", (now.width, 2 * now.height))
            picture.paste(self.previous, (0, 0))
            picture.paste(now, (0, now.height))
        image = folder / "camera.png"
        picture.save(image)
        state = {
            "instruction": self.instruction,
            "tick": tick,
            "seconds_left": round((self.limit - tick) / 50, 2),
            "check": check,
            "evidence": evidence,
            "choices": choices,
        }
        if not opening:
            state.update(
                original_goals=self.initial,
                remaining=self.remaining,
                previous_tick=self.last,
                last_action=self.history[-1]["executed"],
            )
        spec = schema(choices, opening)
        prompt = START if opening else REVIEW
        if "local_pick" in choices and "hold" in choices:
            prompt += """\nThe previous skill has completed and the robot has stepped back for a NEW full scan.
Choose ONE next feasible subtask from the outstanding goals. A closed receiver must be opened BEFORE
picking up the next item. For local_pick, directive MUST name BOTH the object to grasp and the open receiving
container into which it should be placed. Set directive to one short imperative sentence naming the exact object and
destination for the chosen action. Do not describe a sequence in directive. Respect the original order."""
            if "open_access" not in choices:
                prompt += "\nAn opening was already attempted. If open, place the next object now. Otherwise hold. Do not repeat the same opening."
        if "rescan" in choices:
            prompt += (
                "\nIf the current skill is done and other objects or mechanisms remain, choose rescan."
            )
        fingerprint = hashlib.sha256(image.read_bytes()).hexdigest()
        meta = {"prompt": prompt, "state": state, "schema": spec, "image_sha256": fingerprint}
        save(folder / "context.json", meta)
        start = time.monotonic()
        problem = None
        try:
            if self.replay is None:
                response = request(prompt, state, image, folder, schema=spec)
            else:
                old = Path(self.replay) / folder.name
                if meta != read(old / "context.json"):
                    raise AssertionError(f"observation mismatch at tick {tick}")
                import json

                response = json.loads((old / "raw.txt").read_text())
            answer = validate(response, choices, opening)
        except (TypeError, KeyError, ValueError) as exc:
            problem = str(exc)[:140]
            answer = {
                "action": "hold" if "hold" in choices else next(iter(choices)),
                "remaining": self.remaining,
            }
            if not opening:
                answer.update(verdict="uncertain", observation="invalid reply")
        if opening:
            self.initial = answer["remaining"]
        self.issued = {
            "tick": tick,
            "previous_tick": self.last,
            "check": check,
            "choices": list(choices),
            "evidence": evidence,
            "camera_sha256": fingerprint,
            "answer": answer,
            "invalid": problem,
            "wall_s": round(time.monotonic() - start, 3),
        }
        self.previous = now
        self.last = tick
        return answer

    def commit(self, action, detail):
        if self.issued is None or action not in self.issued["choices"]:
            raise ValueError("unavailable skill")
        event = self.issued
        answer = event["answer"]
        if answer["remaining"] or (answer.get("verdict") == "achieved" and action == "finish"):
            self.remaining = answer["remaining"]
        # A single scan cannot complete a downstream action. Preserve the suffix even
        # when the VLM abbreviates the outstanding list to the next directive.
        if "directive" in answer and self.history:
            self.remaining = preserve_pending(self.history[-1]["remaining"], self.remaining)
        event.update(executed=action, detail=detail, remaining=self.remaining)
        self.history.append(event)
        self.issued = None
        save(self.out / "timeline.json", self.history)
        return event


class Geometry(Planner):
    """Ablation. Fixed dispatch with the same initial proposals, measured corrections and no later Qwen."""

    def propose(self, tick, rgb, check, choices, evidence):
        if self.issued is not None or tick <= self.last or tick >= self.limit:
            raise ValueError("out-of-order geometry check")
        action = next(
            k
            for k in (
                "local_pick",
                "access",
                "begin",
                "reaim",
                "grasp",
                "regrasp",
                "withdraw",
                "transfer",
                "release",
                "repull" if evidence.get("high_hook") else "replan_sweep",
                "replan_sweep",
                "sweep",
                "inspect_source",
                "resweep",
                "next_stage",
                "finish",
            )
            if k in choices
        )
        ans = {"action": action, "remaining": [], "verdict": "uncertain", "observation": "fixed policy"}
        self.issued = {
            "tick": tick,
            "previous_tick": self.last,
            "check": check,
            "choices": list(choices),
            "evidence": evidence,
            "camera_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "answer": ans,
            "invalid": None,
            "wall_s": 0.0,
        }
        self.last = tick
        return ans
