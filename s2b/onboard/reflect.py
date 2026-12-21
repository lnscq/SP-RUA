"""Review egocentric photos. This process consumes no world or simulator files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from s2b.agent import ask, save

from .repertoire import alternatives
from .skills import signature

PROMPT = """You review an attempt by a robot. The four head-camera frames are in
chronological order, upper left, upper right, lower left, lower right. The robot
and the camera move. Look at the relationship between the objects and the hands,
not merely the displacement of pixels. Use only visible evidence. Be conservative.
Respond in JSON. 'prerequisite' is true when the first requested subtask has been
completed, or there is only one subtask. 'moved' means the required object was
visibly displaced or changed configuration. 'lifted' means the object is visibly
held off its support by the robot, not lying down or just touching the robot.
'finished' means all requested effects are visible, including final placement
and any required lift. A hidden final object alone is insufficient evidence."""

FIELDS = ("prerequisite", "moved", "lifted", "finished")
SCHEMA = dict(
    type="object",
    properties={k: dict(type="boolean") for k in FIELDS},
    required=list(FIELDS),
    additionalProperties=False,
)


def read(path):
    return json.loads(path.read_text())


def panels(folder):
    frames = read(folder / "views.json")["images"]
    names = [x["name"] for x in frames]
    if "clear_grip" in names:
        keys = ("approach", "clear_grip", "lift" if "lift" in names else "lower", "observe")
    elif "lift" in names:
        keys = ("approach", "lift", "position", "observe")
    elif "drive" in names:
        keys = [names[round(f * (len(names) - 1))] for f in (0.0, 0.41, 0.74, 0.91)]
    else:
        keys = [names[i] for i in np.rint(np.linspace(0, len(names) - 1, 4)).astype(int)]
    W, H = 405, 227
    montage = Image.new("RGB", (W * 2, H * 2))
    for i, key in enumerate(keys):
        if key not in names or not key.replace("_", "").isalnum():
            raise ValueError("invalid photo key")
        with Image.open(folder / (key + ".png")) as img:
            montage.paste(
                img.convert("RGB").resize((W, H), Image.Resampling.LANCZOS), (W * (i % 2), H * (i // 2))
            )
    return montage


def review(folder, instruction):
    dst = folder / "review"
    dst.mkdir(exist_ok=True)
    photo = dst / "sequence.png"
    panels(folder).save(photo)
    packet = dict(instruction=instruction)
    request_hash = hashlib.sha256(
        photo.read_bytes() + (PROMPT + json.dumps([SCHEMA, packet])).encode()
    ).hexdigest()
    if (dst / "review.json").exists():
        record = read(dst / "review.json")
        if record["input_sha256"] != request_hash:
            raise ValueError("changed review packet")
        return record["judgment"]
    judgment = ask(PROMPT, packet, photo, dst, schema=SCHEMA)
    if set(judgment) != set(FIELDS) or not all(isinstance(v, bool) for v in judgment.values()):
        raise ValueError("invalid visual judgment")
    save(dst / "review.json", dict(input_sha256=request_hash, judgment=judgment))
    return judgment


def source_map(root):
    result = {}
    for path in sorted((root / "vision").glob("*/features.json")):
        instruction = read(root / "input" / path.parent.name / "observation.json")["instruction"]
        for feat in alternatives(read(path), instruction):
            key = signature(feat)
            if key in result:
                raise ValueError("practice a single instance per program and run")
            result[key] = dict(instruction=instruction, src=path.parent.name, features=feat)
    return result


def cases(root, number):
    paths = source_map(root)
    folder = root / ("first" if not number else f"round_{number:02d}")
    for p in sorted(folder.glob("*/motion.json" if not number else "*/*/motion.json")):
        features = read(p)["features"]
        entry = paths[signature(features)]
        if features != entry["features"]:
            raise ValueError("motion and sensor packet disagree")
        yield p.parent, entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--round", type=int, nargs="+", required=True)
    p.add_argument("--skills", nargs="+")
    opt = p.parse_args()
    for number in opt.round:
        for folder, entry in cases(opt.root, number):
            if opt.skills and signature(entry["features"]) not in opt.skills:
                continue
            print(folder, review(folder, entry["instruction"]), flush=True)


if __name__ == "__main__":
    main()
