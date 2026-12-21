"""One visual DSL and one shared visual grounding request across all instructions."""

import argparse
import json
import re
from pathlib import Path

from s2b.agent import ask, save

SYSTEM = """Act as a two-handed humanoid. Translate the instruction into an ordered list of physical interactions using the head camera. Preserve the user's action verbs, order and requested body parts. For a movable mechanism choose its actual mechanical motion. Use exactly the following JSON format:
{"moves":[{"action":string, "tool":string, "part":string, "destination":string or null}]}
action must be one of:
"fold_down" (rotate a hinged panel toward its base),
"pull" (translate a sliding part toward the body),
"push" (move a large obstacle away by walking),
"carry" (pick up and deposit a portable item),
"sweep" (slide an item along its support),
"kick" (drive a ground object with the feet).
tool is "left", "right", "both" or "feet". For small objects use the single hand on their side. Use both hands on large push bars.
part is the short, specific visual description of the feature the robot should actually touch, such as a grip instead of an entire device. destination is the receiving region to move an item to, null if no separate destination. Include prerequisite interactions. Never add a movement to return the mechanism to its starting state. No prose outside JSON."""

LOCATE = """You are localizing visible regions in this image. Give a tight bounding box for EACH query. Use visual edges, even if the object is cut off by the image boundary. Return a single JSON object with the exact query keys mapped to [x_min, y_min, x_max, y_max] normalized from 0 to 1000. x increases right and y down. Use null if the region is occluded or not visible. Only return JSON."""
KEYS = {"action", "tool", "part", "destination"}
CHOICES = ("fold_down", "pull", "push", "carry", "sweep", "kick")


def validate(p):
    if (
        not isinstance(p, dict)
        or set(p) != {"moves"}
        or not isinstance(p["moves"], list)
        or not 1 <= len(p["moves"]) <= 6
    ):
        raise ValueError("need 1 to 6 physical interactions")
    for v in p["moves"]:
        if (
            not isinstance(v, dict)
            or set(v) != KEYS
            or v["tool"] not in ("left", "right", "both", "feet")
            or v["action"] not in CHOICES
        ):
            raise ValueError("bad interaction")
        for name in ("part", "destination"):
            if name == "destination" and v[name] is None:
                continue
            if not isinstance(v[name], str) or not 0 < len(v[name]) <= 150:
                raise ValueError("bad region name")
    return p["moves"]


def queries(p, instruction):
    items = {}
    for i, m in enumerate(validate(p), 1):
        # Retain ordinal disambiguation even if the model shortened a noun phrase.
        part = m["part"]
        for qualifier, noun in re.findall(
            r"\b(top|upper|bottom|lower|middle|leftmost|rightmost) (\w+)\b", instruction, re.I
        ):
            if part.lower().startswith(noun.lower()):
                part = qualifier + " " + part
        items[f"part_{i}"] = part
        name = m["destination"]
        # Preserve explicit directional noun phrases if the planner omitted one.
        if not name and i == len(p["moves"]):
            phrase = re.search(
                r"\b(?:into|inside|onto|to|towards?) (?:the |a |an )?([^.,;]+)", instruction, re.I
            )
            if phrase:
                name = phrase.group(1)
        if name:
            items[f"destination_{i}"] = name
    return items


def box_schema(items):
    box = dict(type="array", minItems=4, maxItems=4, items=dict(type="integer", minimum=0, maximum=1000))
    return dict(
        type="object",
        properties={name: {"anyOf": [box, {"type": "null"}]} for name in items},
        required=list(items),
        additionalProperties=False,
    )


def combine(p, regions, instruction):
    if not isinstance(regions, dict) or set(regions) != set(queries(p, instruction)):
        raise ValueError("unmatched visual regions")
    for b in regions.values():
        if b is not None and (
            not isinstance(b, list)
            or len(b) != 4
            or not all(type(x) in (int, float) and 0 <= x <= 1000 for x in b)
            or b[0] >= b[2]
            or b[1] >= b[3]
        ):
            raise ValueError("bad image box")
    return dict(
        moves=[
            dict(m, box=regions[f"part_{i + 1}"], goal=regions.get(f"destination_{i + 1}"))
            for i, m in enumerate(p["moves"])
        ]
    )


def generate(src, dst):
    record = json.loads((src / "observation.json").read_text())
    dst.mkdir(exist_ok=False, parents=True)
    img = dst / "image.png"
    img.write_bytes((src / "rgb_0000.png").read_bytes())
    res = ask(SYSTEM, dict(instruction=record["instruction"]), img, dst)
    print(res, flush=True)
    locate = dst / "locate"
    locate.mkdir()
    (locate / img.name).write_bytes(img.read_bytes())
    objects = queries(res, record["instruction"])
    regions = ask(LOCATE, objects, locate / img.name, locate, schema=box_schema(objects))
    print(regions, flush=True)
    resolve_missing(res, regions, record["instruction"], dst)


def resolve_missing(program, regions, instruction, dst):
    objects = queries(program, instruction)
    missing = {name: label for name, label in objects.items() if regions.get(name) is None}
    if missing:
        retry = dst / "second_look"
        retry.mkdir()
        img = retry / "image.png"
        img.write_bytes((dst / "image.png").read_bytes())
        prompt = (
            LOCATE
            + " Look carefully at the foreground and the image borders. Report the visible portion of any partly visible object. Use the quoted instruction as context. "
            + instruction
        )
        extra = ask(prompt, missing, img, retry, schema=box_schema(missing))
        regions = {**regions, **extra}
    save(dst / "intent.json", combine(program, regions, instruction))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    opt = a.parse_args()
    for src in sorted(opt.input.iterdir()):
        if not src.is_dir():
            continue
        try:
            generate(src, opt.out / src.name)
        except ValueError as exc:
            save(opt.out / src.name / "error.json", dict(error=str(exc)))
            print(exc, flush=True)


if __name__ == "__main__":
    main()
