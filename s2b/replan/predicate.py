"""One prerequisite at a time. The model judging an aperture never sees the final placement request."""

import hashlib
import json
import time

from PIL import Image

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.rua.client import request
from s2b.subgoal.agent import Planner, enum, obj

CHECK = """Look at the CURRENT head-camera frame. Evaluate ONLY the access opening. Is there an
exposed receiving cavity under the top surface? Look for an interior area bounded by a separate,
protruding front lip and the top edge. A handle or a thin line on a closed face does not suffice.
Choose one offered action. 'sweep' or 'replan_sweep' requires a visibly open receiving cavity.
If closed, prefer a different pull when offered. If uncertain, ask for a look. A hand can occlude the
opening. Do not evaluate any later action. Give a short, concrete visual observation."""

CHECK_SOURCE = """Inspect the CURRENT frame from beside the cabinet. Is the drawer open NOW?
If the drawer has been pulled out and its interior is visible, choose exposed and enter_tray.
If flush against the cabinet, choose flush and hold. If the opening is uncertain or obscured, hold.
Look for the tray extending beyond the upper surface. A handle alone is not evidence of opening."""


def decide(ans, options, cue=None):
    if (
        not isinstance(ans, dict)
        or set(ans) != {"observation", "opening", "action"}
        or ans["action"] not in options
        or not isinstance(ans["observation"], str)
        or not 0 < len(ans["observation"].strip()) <= 260
        or ans["opening"] not in ("exposed", "flush", "unclear")
    ):
        raise ValueError("invalid aperture inspection")
    act = ans["action"]
    if cue is not None and act in ("sweep", "replan_sweep") and not cue.get("separate_transverse_edges"):
        return "look" if "look" in options else "hold"
    if (act in ("sweep", "replan_sweep", "enter_tray") and ans["opening"] != "exposed") or (
        act == "repull" and ans["opening"] == "exposed"
    ):
        return "look" if "look" in options else "hold"
    return act


class BoundaryPlanner(Planner):
    inspect_access = False

    def propose(self, tick, rgb, check, choices, evidence):
        if not self.inspect_access:
            return super().propose(tick, rgb, check, choices, evidence)
        if (
            tick <= self.last
            or tick >= self.limit
            or self.issued is not None
            or "hold" not in choices
            or not ("sweep" in choices or "enter_tray" in choices)
        ):
            raise ValueError("no stable opening inspection")
        folder = self.out / f"{len(self.history):02d}_{tick:04d}"
        folder.mkdir(parents=True)
        now = Image.fromarray(rgb).convert("RGB")
        image = folder / "camera.png"
        now.save(image)
        spec = obj(
            observation={"type": "string", "maxLength": 260},
            opening=enum(("exposed", "flush", "unclear")),
            action=enum(choices),
        )
        fingerprint = hashlib.sha256(image.read_bytes()).hexdigest()
        evidence = {**evidence, "visual_rim_check": self.inspect_access}
        source = "enter_tray" in choices
        prompt = CHECK_SOURCE if source else CHECK
        state = {
            "check": "source still accessible" if source else "receiving cavity is visibly open",
            "evidence": evidence,
            "choices": choices,
            "seconds_left": round((self.limit - tick) / 50, 2),
        }
        meta = {"prompt": prompt, "state": state, "schema": spec, "image_sha256": fingerprint}
        save(folder / "context.json", meta)
        start = time.monotonic()
        problem = None
        try:
            if self.replay:
                old = self.replay / folder.name
                if read(old / "context.json") != meta:
                    raise AssertionError("different aperture input")
                ans = json.loads((old / "raw.txt").read_text())
            else:
                ans = request(prompt, state, image, folder, schema=spec)
            action = decide(ans, choices, self.inspect_access)
            verdict = {"exposed": "achieved", "flush": "failed", "unclear": "uncertain"}[ans["opening"]]
            seen = ans["observation"]
            if action != ans["action"]:
                problem = "incompatible action and aperture"
        except (ValueError, KeyError, TypeError) as exc:
            problem = str(exc)[:140]
            seen = "invalid aperture reply"
            verdict = "uncertain"
            action = "look" if "look" in choices else "hold"
        # Observation of an opening alone cannot establish a later transfer.
        goals = list(self.remaining)
        if verdict == "achieved" and goals and goals[0]["skill"] == "open":
            goals = goals[1:]
        answer = {"action": action, "verdict": verdict, "remaining": goals, "observation": seen}
        self.issued = {
            "tick": tick,
            "previous_tick": self.last,
            "check": state["check"],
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
