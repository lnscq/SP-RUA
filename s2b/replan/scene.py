"""One visual subgoal proposal, separate from the agent's later dispatch decision."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.onboard.intent import LOCATE, box_schema
from s2b.onboard.reflect import read
from s2b.rua.client import request
from s2b.subgoal.agent import enum, obj

from .recall import agrees, crop, restore, valid

LABEL = {"type": "string", "maxLength": 96}
FORM = obj(
    need=enum(("access", "transfer", "close", "inspect", "done")),
    item=LABEL,
    destination=LABEL,
    posture=enum(("upright", "lying", "other", "unknown")),
    mechanism=enum(("slide", "swing", "none")),
    grip=LABEL,
    mechanism_role=enum(("source", "destination", "none")),
    state=enum(("open", "closed", "uncertain", "none")),
    reason={"type": "string", "maxLength": 170},
)
INTENT = """You are looking at a new calibrated head-camera frame. The previous action was only attempted.
Describe the NEXT unfinished manipulation in the user's order. This is a proposal. No movement will
run until a second decision after locating objects and checking physical feasibility.
Always specify the portable item and the intended destination of the current transfer (even if access
must be gained first). Use short, distinct visual noun phrases with left/right and vertical qualifiers.
Use the original instruction to restore any missing prerequisite. Never skip ahead to moving a receiver
before its contents are placed. Keep the previous intended transfer during a new look.
If a drawer or door is relevant, give the mechanism (slide for a drawer, swing for a hinged door),
whether the item must come OUT OF it (source) or go INTO it (destination), and the exact grip
or handle. Identify the exact compartment in the grip label too. If the destination is a drawer or
cupboard then mechanism_role=destination. If already open request transfer rather than more access.
For state, look for a projecting drawer FRONT with visible space behind it, or a door swung out with
the interior exposed. Do NOT assume access from a pull command or the handle alone. Report uncertain
when unclear. Use need=access to open a closed source or destination, transfer for a pick and place,
close ONLY after the requested transfer is already visible, inspect when occluded, done only when all
goals are visibly met. Name only things asked for. Use empty strings for inapplicable text fields.
Do not output coordinates. Use concise English."""


def validate(plan):
    if not isinstance(plan, dict) or plan.keys() != FORM["properties"].keys():
        raise ValueError("malformed physical proposal")
    for k, spec in FORM["properties"].items():
        value = plan[k]
        if not isinstance(value, str) or len(value) > spec.get("maxLength", 32):
            raise ValueError("invalid label")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError("unknown proposal")
    if plan["need"] == "transfer" and not (plan["item"].strip() and plan["destination"].strip()):
        raise ValueError("both endpoints of a transfer are required")
    if plan["need"] in ("access", "close") and plan["mechanism"] == "none":
        raise ValueError("no contact mechanism identified")
    if plan["mechanism"] != "none" and (not plan["grip"].strip() or plan["mechanism_role"] == "none"):
        raise ValueError("missing grip or mechanism role")
    return plan


def query_names(plan):
    queries = {"target": plan["item"], "receiver": plan["destination"]}
    if plan["mechanism"] != "none":
        queries["handle"] = plan["grip"]
    return {
        k: v
        for k, v in queries.items()
        if v.strip() and v.strip().lower() not in {"none", "unknown", "n/a"}
    }


class Session:
    def __init__(self, scan, attempt, nscan):
        self.scan = scan
        self.dest = scan.dest / f"decision_{attempt}"
        self.dest.mkdir()
        self.replay = Path(scan.replay) / self.dest.name if scan.replay else None
        self.rgb = np.array(Image.open(scan.dest / scan.frames[0]["image"]).convert("RGB"))
        self.tick = round(scan.frames[0]["t"] * 50) + nscan

    def ask(self, name, rgb, prompt, context, schema):
        folder = self.dest / name
        folder.mkdir()
        image = folder / "image.png"
        Image.fromarray(rgb).save(image)
        meta = {
            "prompt": prompt,
            "input": context,
            "schema": schema,
            "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        }
        save(folder / "context.json", meta)
        if self.replay is not None:
            old = self.replay / name
            if read(old / "context.json") != meta:
                raise AssertionError(f"repair input changed in {old}")
            return json.loads((old / "raw.txt").read_text())
        return request(prompt, context, image, folder, schema=schema)

    def propose(self, planner, recall, last, feedback):
        state = {
            "instruction": planner.instruction,
            "goals": planner.initial,
            "remaining": planner.remaining,
            "last_attempted": last,
            "previous_observation": planner.history[-1]["answer"].get("observation"),
            "earlier_labels_not_locations": recall.names(),
            "feedback": feedback,
        }
        return validate(self.ask("propose", self.rgb, INTENT, state, FORM))

    def locate(self, plan, recall, *, focused=False, prior=None):
        names = query_names(plan)
        if not names:
            raise ValueError("no regions proposed")
        remembered = {k: recall.search(self.rgb, label, self.tick) for k, label in names.items()}
        prompt = (
            LOCATE
            + " For a receptacle, mark its visible receiving area, not the entire surrounding furniture. A handle is the hand contact, not the panel."
        )
        boxes = self.ask("locate", self.rgb, prompt, names, box_schema(names))
        if not isinstance(boxes, dict):
            raise TypeError("malformed visual localization")
        output = {k: [] for k in names}

        def note(k, box, source):
            if valid(box) and box not in [z["box"] for z in output[k]]:
                output[k].append({"box": box, "source": source})

        for k in names:
            note(k, boxes.get(k), "image")
        missing = {k: v for k, v in names.items() if not output[k]}
        if missing and not focused:
            # Same second-look mechanism as at the opening, restricted to missing
            # queries. Change context without changing the calibration frame.
            repeated = self.ask(
                "second_look",
                self.rgb,
                LOCATE + " Inspect small objects and the image boundaries. Return the visible part only. "
                "Context: " + read(self.scan.dest / "observation.json")["instruction"],
                missing,
                box_schema(missing),
            )
            for k in missing:
                note(k, repeated.get(k), "second_look")
        if focused:
            for k, v in names.items():
                hint = boxes.get(k)
                if remembered[k] and (not valid(hint) or agrees(remembered[k]["box"], hint)):
                    hint = remembered[k]["box"]
                if not valid(hint) and prior:
                    hint = prior.get(k)
                try:
                    patch, window = crop(self.rgb, hint if valid(hint) else None)
                except ValueError:
                    patch, window = crop(self.rgb)
                local = {k: v}
                detail = self.ask(
                    "detail_" + k,
                    patch,
                    prompt
                    + " This is an enlarged crop of the same current frame. Use its own normalized coordinates.",
                    local,
                    box_schema(local),
                )
                note(k, restore(detail.get(k), window, self.rgb.shape), "crop")
        for k, v in names.items():
            if remembered[k] and any(agrees(remembered[k]["box"], c["box"]) for c in output[k]):
                note(k, remembered[k]["box"], "matched")
            # Remember only observations of this camera frame, never coordinates from a different view.
            for candidate in output[k]:
                if candidate["source"] != "matched":
                    recall.note(self.tick, self.rgb, v, candidate["box"])
        save(self.dest / "regions.json", {"labels": names, "matches": remembered, "boxes": output})
        return output
