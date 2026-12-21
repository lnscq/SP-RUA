"""Ask a local VLM for image landmarks and deproject using only the calibrated RGB-D sensor."""

from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from s2b.agent import ask, save
from s2b.model import ROOT
from .scene import TASKS, load
from .vision import Viewer
from .episode import Driver

POINTS = {
    "lid": {
        "screen_top": "middle of the very top edge of the display",
        "screen": "middle of the dark screen",
        "keyboard": "middle of the keys",
        "edge": "front edge of the laptop base",
    },
    "kick": {
        "ball": "center of the soccer ball",
        "left_post": "foot of left goalpost",
        "right_post": "foot of right goalpost",
    },
    "cart": {
        "handle": "middle of the visible horizontal metal handrail",
        "elbow": "bend joining the rail to its support",
        "deck": "visible flat cart bed",
    },
    "drawer": {
        "can": "center of the red can",
        "can_top": "top lid of the red can",
        "handle": "center of the highest drawer pull, on the horizontal bar",
        "front": "middle of the top drawer front",
    },
    "pick": {
        "object": "center of the tall narrow cylinder",
        "object_top": "center of its small circular top",
        "base": "table surface at the foot of the cylinder",
        "box": "center of the empty interior of the open container",
        "rim": "top of front wall of the box",
    },
}
PROMPT = """You locate objects in a robot camera image. For each requested key pick a single point ON the specified visible surface. Answer with a JSON object mapping the supplied keys to [x,y] pairs, with both coordinates normalized to 0..1000. x goes from left to right and y goes from top to bottom. Point as accurately as you can. Do not provide boxes, explanations, or any additional fields."""


def deproject(data, uv):
    z = data["metres"]
    h, w = z.shape
    K = data["intrinsic"]
    x, y = np.clip(np.rint(np.asarray(uv) * [w / 1000, h / 1000]).astype(int), [0, 0], [w - 1, h - 1])
    d = float(np.median(z[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]))
    cam = np.array([(x + 0.5 - K[0, 2]) / K[0, 0], -(y + 0.5 - K[1, 2]) / K[1, 1], -1.0])
    world = data["camera_xyz"] + data["camera_matrix"] @ cam * d
    return dict(pixel=[int(x), int(y)], depth=round(d, 5), world=world.round(4).tolist())


def ground(task, root, scene="scene_10", tracker="g1_o6_grip"):
    folder = root / task / "ground"
    folder.mkdir(exist_ok=True, parents=True)
    w = load(task, scene, tracker)
    state = Driver(w)
    q = state.d.qpos
    obs = dict(instruction=w.scene["locoman"]["instruction"], points=POINTS[task])
    if not (folder / "raw.txt").exists():
        with Viewer(w.scene) as cam:
            cam.head(q, folder)
        points = ask(PROMPT, obs, folder / "observation.png", folder, 23)
    else:
        points = json.loads((folder / "raw.txt").read_text())
    with np.load(folder / "depth.npz") as dep:
        result = {
            k: deproject(dep, v) for k, v in points.items() if k in POINTS[task] and v is not None
        }
    image = Image.open(folder / "observation.png")
    dr = ImageDraw.Draw(image)
    for k, v in result.items():
        x, y = v["pixel"]
        dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#f63322", outline="white")
        dr.text((x + 5, y - 6), k, "white", stroke_width=1, stroke_fill="black")
    image.save(folder / "points.png")
    save(folder / "measured.json", result)
    save(
        folder / "robot.json",
        dict(
            pelvis_xyz=q[:3].round(4).tolist(),
            yaw_deg=round(
                float(np.degrees(np.arctan2(state.d.xmat[w.kp[0], 3], state.d.xmat[w.kp[0], 0]))), 3
            ),
            instruction=obs["instruction"],
            time_limit_s=w.scene["locoman"]["seconds"],
        ),
    )
    return result


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, default=ROOT / "results/locoman/vision")
    a.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    a.add_argument("--scene", default="scene_10")
    args = a.parse_args()
    for task in args.tasks:
        result = ground(task, args.out, args.scene)
        print(task, result, flush=True)
