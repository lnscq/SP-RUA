"""Single frozen policy. Inputs are a caption, local proprioception and first-person RGB frames."""

import time
from functools import lru_cache
from urllib.error import URLError

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from s2b.agent import ask, save
from s2b.onboard.intent import (
    LOCATE,
    SYSTEM,
    box_schema,
    queries,
    resolve_missing,
    validate,
)
from s2b.onboard.memory import compatible, decide
from s2b.onboard.reflect import read
from s2b.onboard.skills import compile_skill, signature
from s2b.onboard.vision import View, describe, project
from s2b.sim import Command

from .retarget import nearest

PROMPT = SYSTEM.replace(
    "Never add a movement to return the mechanism to its starting state.",
    "Preserve every explicitly requested phase.",
).replace(
    '"kick" (drive a ground object with the feet).',
    """"kick" (drive a ground object with the feet toward a visible destination),
"imitate" (retrieve and adapt a demonstrated whole-body movement).
Prefer a matching contact primitive or pull followed by placement for straightforward interactions.
Use imitate as the sole action if the instruction requires other physical skills, such as climbing or
crossing, opening a hinged door, foot pressure, grasping from the floor, two-arm carrying or sequences
that cannot be represented by those interactions. Preserve the full instruction when retrieving.""",
)
cv2.setNumThreads(1)


@lru_cache(4)
def load_bank(path):
    b = read(path / "bank.json")
    b["descriptors"] = np.load(path / "descriptors.npy", allow_pickle=False)
    return b


def request(prompt, state, image, dst, **params):
    for attempt in range(3):
        try:
            return ask(prompt, state, image, dst, **params)
        except (URLError, TimeoutError, ConnectionError) as exc:
            if attempt == 2:
                raise RuntimeError("local VLM transport failed") from exc
            time.sleep(2**attempt)


def generate(packet, out):
    """Single intent and grounding attempt. No transcript is customized per task."""
    info = read(packet / "observation.json")
    instruction = info["instruction"]
    out.mkdir(parents=True, exist_ok=True)
    img = out / "image.png"
    img.write_bytes((packet / "rgb_0000.png").read_bytes())
    result = request(PROMPT, {"instruction": instruction}, img, out)
    if (
        isinstance(result, dict)
        and isinstance(result.get("moves"), list)
        and any(isinstance(m, dict) and m.get("action") == "imitate" for m in result["moves"])
    ):
        return None
    validate(result)
    loc = out / "locate"
    loc.mkdir(exist_ok=True)
    image = loc / "image.png"
    image.write_bytes(img.read_bytes())
    objects = queries(result, instruction)
    regions = request(LOCATE, objects, image, loc, schema=box_schema(objects))
    if not isinstance(regions, dict):
        raise ValueError("missing region object")
    resolve_missing(result, regions, instruction, out)
    features = describe(View(packet), read(out / "intent.json"))
    save(out / "features.json", features)
    return features


def relative(features, instruction, memory):
    if not features:
        raise ValueError("retrieval requested")
    decide(features, instruction, None)
    key = signature(features)
    # A solitary pull can reuse the prerequisite even if a sequence is absent.
    if key == "pull" and len(features) == 1:
        for entry in memory["skills"]:
            if entry["actions"][0] == "pull" and compatible(
                dict(actions=["pull"], shape=entry["shape"][:1]), features
            ):
                coeff = {k: v for k, v in entry["weights"].items() if k.startswith("0/")}
                return features, coeff
    f, w, hit = decide(features, instruction, memory)
    if not hit:
        raise ValueError("no compatible relative action")
    if key == "carry":
        source = np.array(f[0]["center"])
        target = np.array(f[0]["goal"])
        if source[2] < 0.46 or target[2] < 0.4 or np.linalg.norm(target[:2] - source[:2]) > 0.60:
            raise ValueError("requires a different stance during transport")
    return f, w


def compile_program(record, bank):
    if record["route"] == "relative":
        return compile_skill(record["features"], record["weights"])[0], {}
    i = record["skill"]
    with np.load(bank / f"{i:04d}.npz", allow_pickle=False) as motion:
        ref, hands = motion["ref"], motion["fingers"]
    cmd = Command(ref, hands, np.zeros(len(ref)))
    cmd.check(12)
    with np.load(bank / f"{i:04d}.views.npz", allow_pickle=False) as data:
        anchors = data["gray"]
    start = int(load_bank(bank)["skills"][i]["lead"])
    return cmd, {
        start + round((len(ref) - 1 - start) * u): a for u, a in zip((0.30, 0.58, 0.78), anchors, strict=True)
    }


def plan(packet, out, memory, bank):
    info = read(packet / "observation.json")
    caption = info["instruction"]
    try:
        raw = generate(packet, out)
        feat, weights = relative(raw, caption, memory)
        record = dict(route="relative", program=signature(feat), features=feat, weights=weights)
        command, anchors = compile_program(record, bank)
    except (
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        cv2.error,
        np.linalg.LinAlgError,
    ) as exc:
        # The same language/image matching rule is used whether the model asked
        # for an example or the geometric actuator cannot express the command.
        rgb = np.array(Image.open(packet / "rgb_0000.png").convert("RGB"))
        skills = load_bank(bank)
        idx, cost = nearest(caption, rgb, skills)
        record = dict(
            route="demonstration", skill=idx, visual_cost=cost, program="imitate", reason=str(exc)[:140]
        )
        command, anchors = compile_program(record, bank)
    save(out / "decision.json", record)
    return command, anchors, record


def visual_delta(anchor, rgb, odom, lens):
    """Match visible texture between the human and new first-person views.

    Only accept a small consensual displacement near a projected palm. Convert
    the image motion to metres using the measured hand range, not object depth.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if gray.shape != anchor.shape:
        anchor = cv2.resize(anchor, gray.shape[::-1])
    sift = cv2.SIFT_create(nfeatures=600, contrastThreshold=0.035)
    points, a = sift.detectAndCompute(anchor, None)
    query, b = sift.detectAndCompute(gray, None)
    delta = np.zeros((2, 3))
    if a is None or b is None or min(len(a), len(b)) < 10:
        return delta
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a, b, k=2)
    good = [m for m, n in pairs if m.distance < 0.70 * n.distance]
    if len(good) < 7:
        return delta
    origin, axes = odom.camera(lens)
    src = np.array([points[m.queryIdx].pt for m in good])
    dst = np.array([query[m.trainIdx].pt for m in good])
    motion = dst - src
    wrists = odom.poses[2:4]
    pos = wrists[:, :3] + Rotation.from_quat(wrists[:, 3:], scalar_first=True).apply(odom.w.profile.palm)
    uv = project(pos, lens.K, origin, axes)
    for i, pixel in enumerate(uv):
        depth = (pos[i] - origin) @ axes[:, 2]
        if not 0.18 < depth < 1.25:
            continue
        near = np.linalg.norm(dst - pixel, axis=1)
        nearby = motion[(near > 20) & (near < 135) & (np.linalg.norm(motion, axis=1) < 50)]
        if len(nearby) < 7:
            continue
        shift = np.median(nearby, axis=0)
        agree = nearby[np.linalg.norm(nearby - shift, axis=1) < 6]
        if len(agree) < max(6, 0.6 * len(nearby)):
            continue
        change = axes[:, :2] @ (np.median(agree, axis=0) * depth / lens.K.diagonal()[:2])
        delta[i] = change * min(0.45, 0.025 / max(np.linalg.norm(change), 0.0001))
    return delta


def adjust(cmd, k, delta):
    if (
        np.asarray(delta).shape != (2, 3)
        or not np.isfinite(delta).all()
        or np.max(np.linalg.norm(delta, axis=1)) > 0.025001
    ):
        raise ValueError("unbounded hand correction")
    end = min(len(cmd.ref), k + 120)
    t = np.arange(end - k)
    blend = np.sin(0.5 * np.pi * np.clip(t / 22, 0, 1)) ** 2 * np.clip((120 - t) / 50, 0, 1)
    cmd.ref[k:end, 2:4, :3] += blend[:, None, None] * np.asarray(delta)
