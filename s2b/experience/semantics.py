"""A single contact description schema for selecting experience across instructions."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from s2b.agent import save
from s2b.onboard.intent import LOCATE, box_schema
from s2b.onboard.reflect import read
from s2b.rua.client import request

PROMPT = """Read the instruction and head-camera image. Describe the first physical interaction and its intended outcome. Use these reusable contact types.
slide = draw a sliding mechanism out by its grip.
fold = fold a hinged surface downward.
swing = open a door by pulling the free edge or handle.
depress = push down a latch or lever by hand.
push = drive a large object away by walking.
kick = send a loose item along the ground with a foot.
cross = step over something.
tread = step on something.
lift = grasp and lift or transport a movable item.
other = none of the above.
Keep the identity and ordinal of the actual touch feature in 'target'. For an articulated mechanism identify its handle or lever when applicable. Use a short noun phrase, e.g. a particular handle, not an action. For a pickup, target the object being carried. Say what it rests on. Identify the final receiving object or region of this interaction if visible, otherwise leave the field empty. Indicate how the interaction ends: hold (keep it lifted), into (release inside a container), onto (release on a surface), through (pass or displace), open (leave mechanism open), return (open then close the same part), or other. For a lift classify the geometry as narrow (fits in one hand), wide (requires two hands around the sides), or handled (pickup by a grip). Return the requested JSON only."""
FIELDS = {
    "contact": ["slide", "fold", "swing", "depress", "push", "kick", "cross", "tread", "lift", "other"],
    "target": None,
    "support": None,
    "receiver": None,
    "finish": ["hold", "into", "onto", "through", "open", "return", "other"],
    "grip": ["narrow", "wide", "handled", "none"],
}
SCHEMA = dict(
    type="object",
    properties={
        k: dict(type="string", enum=v) if v else dict(type="string", maxLength=90) for k, v in FIELDS.items()
    },
    required=list(FIELDS),
    additionalProperties=False,
)


def infer(packet, out):
    """All language and grounding requests are identical in train and deployment."""
    out.mkdir(exist_ok=True, parents=True)
    photo = out / "image.png"
    photo.write_bytes((packet / "rgb_0000.png").read_bytes())
    text = read(packet / "observation.json")["instruction"]
    spec = request(PROMPT, {"instruction": text}, photo, out, schema=SCHEMA)
    queries = {"target": spec["target"]}
    if spec["receiver"].strip().lower() not in ["", "none", "null", "n/a", "not visible"]:
        queries["receiver"] = spec["receiver"]
    loc = out / "grounding"
    loc.mkdir(exist_ok=True)
    img = loc / "image.png"
    img.write_bytes(photo.read_bytes())
    boxes = request(LOCATE, queries, img, loc, schema=box_schema(queries))
    result = dict(**spec, box=boxes["target"], goal=boxes.get("receiver"))
    save(out / "semantic.json", result)
    return result


def one(i, port):
    from .resets import TRAIN, ids

    if i not in ids("train") + ids("dev"):
        raise ValueError("training data only")
    os.environ["VLM_PORT"] = str(port)
    dst = TRAIN / "scan" / f"{i:06d}"
    path = dst / "semantic/semantic.json"
    return read(path) if path.exists() else infer(dst / "input", dst / "semantic")


if __name__ == "__main__":
    from .resets import ids

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ports", type=int, nargs="+", default=[18700, 18701, 18702, 18703])
    a = p.parse_args()
    with ProcessPoolExecutor(3 * len(a.ports)) as pool:
        jobs = {
            pool.submit(one, i, a.ports[j % len(a.ports)]): i for j, i in enumerate(ids("train") + ids("dev"))
        }
        for j, job in enumerate(as_completed(jobs), 1):
            try:
                result = job.result()
                print(
                    j, len(jobs), jobs[job], result["contact"], result["target"], result["grip"], flush=True
                )
            except (ValueError, KeyError, TypeError) as exc:
                print(j, "failed", jobs[job], exc, flush=True)
