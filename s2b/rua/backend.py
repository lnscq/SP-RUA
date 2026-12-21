"""Equipment only. Source XML and task identity stay on this side of the sensor interface."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from s2b.agent import save
from s2b.locoman import scene
from s2b.locoman.freeze import checksum
from s2b.locoman.scene import DATA, LOC, load_task_timeouts, profiles
from s2b.model import ROOT, World, scene_xml
from s2b.onboard.reflect import read

RESET_INDEX = LOC / "data/raw_trajectories/training_resets.json"


def cases():
    if mj.__version__ != "3.2.0":
        raise ValueError("native simulation requires MuJoCo 3.2.0")
    items = profiles(DATA)
    if len(items) != 36:
        raise ValueError("need the entire Base task list")
    return [(key, f"scene_{i:02d}") for i in range(20) for key in items]


@lru_cache(1)
def training_resets():
    return read(RESET_INDEX)


def xml_path(task, code):
    if code.startswith("demo_"):
        rel = training_resets()[str(int(code[5:]))]["scene"]
        dst = (LOC / rel).resolve()
        if not dst.is_relative_to(LOC / "data/raw_trajectories"):
            raise ValueError("invalid training reset")
        return dst
    if task not in profiles(DATA) or code not in {f"scene_{i:02d}" for i in range(20)}:
        raise ValueError("not a Base case")
    return DATA / task / code / "scene_43dof.xml"


def setup(task, code):
    path = xml_path(task, code)
    entry = profiles(DATA)[task]
    sha = checksum(path)
    if code.startswith("demo_") and sha != training_resets()[str(int(code[5:]))]["sha256"]:
        raise ValueError("training snapshot changed")
    # The original task controls only the initial robot x,y and heading.
    body = ET.parse(path).find(".//body[@name='pelvis']")
    xy = np.fromstring(body.get("pos"), sep=" ")[:2]
    orientation = Rotation.from_quat(np.fromstring(body.get("quat", "1 0 0 0"), sep=" "), scalar_first=True)
    if code.startswith("demo_"):
        with np.load(ROOT / "data/rua/human" / (code[5:] + ".npz"), allow_pickle=False) as human:
            start = human["root"][0]
        xy = start[:2]
        orientation = Rotation.from_quat(start[3:], scalar_first=True)
    yaw = float(orientation.as_euler("xyz")[2])
    times = load_task_timeouts(DATA, "sonic_1_1")
    return dict(
        robot="g1_o6",
        tracker="g1_o6_grip",
        root_xy=xy.tolist(),
        root_yaw=yaw,
        locoman=dict(
            task=task,
            key=task,
            scene=code,
            seconds=times["seconds"][task],
            instruction=entry["prompt"],
            xml_sha256=sha,
            camera_sha256=entry["camera_sha256"],
        ),
    )


@contextmanager
def paths():
    # The small original five-case helper knows only four scene identifiers.
    # Reuse its exact assembly and expand only path resolution, inside one worker.
    original = scene.xml_path
    try:
        scene.xml_path = xml_path
        yield
    finally:
        scene.xml_path = original


def world(spec):
    key = spec["locoman"]
    path = xml_path(key["task"], key["scene"])
    source = mj.MjModel.from_xml_path(str(path))
    w = World({k: v for k, v in spec.items() if k != "locoman"}, visual=True)
    with paths():
        doc = scene_xml(spec, visual=True)
    original = ET.parse(path)
    # Preserve every non-robot default, mechanism coupling and custom record.
    # Rendering and dynamics use one model. No masking of scoring geometry.
    for tag, skip in [("default", 1), ("equality", 0), ("custom", 0), ("sensor", 1)]:
        for extra in original.findall(tag)[skip:]:
            doc.append(extra)
    # Some publisher repairs are in the first asset block, alongside the
    # original robot meshes. Import only referenced missing definitions.
    block = doc.find("asset")
    supplied = {(el.tag, el.get("name")) for el in block}
    first = original.findall("asset")[0]
    for tag in ("mesh", "material", "texture", "hfield"):
        used = {el.get(tag) for el in doc.iter() if el.get(tag)}
        for el in first.findall(tag):
            if el.get("name") not in used or (tag, el.get("name")) in supplied:
                continue
            if "file" in el.attrib:
                file = (path.parent / el.get("file")).resolve()
                if not file.is_relative_to(LOC):
                    raise ValueError("nonlocal asset")
                el.set("file", str(file))
            block.append(el)
    m = mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
    if m.neq != w.m.neq + source.neq:
        raise ValueError("missing mechanism coupling")
    if not all(m.joint(name).id == w.m.joint(name).id for name in [*w.joints, *w.fingers]):
        raise ValueError("robot ordering changed")
    if not all(m.actuator(i).name == w.m.actuator(i).name for i in range(w.m.nu)):
        raise ValueError("actuator order changed")
    if not np.array_equal([m.body(name).id for name in w.keypoints], w.kp):
        raise ValueError("body order changed")
    initial = m.qpos0.copy()
    initial[: w.m.nq] = w.initial
    w.extra_act = np.arange(w.m.nu, m.nu)
    w.initial = initial
    w.sites = np.array([m.site(side + "_palm").id for side in ("L", "R")])
    w.m = m
    w.scene = spec
    for attr in (
        "timestep",
        "solver",
        "iterations",
        "ls_iterations",
        "cone",
        "impratio",
        "integrator",
        "tolerance",
        "ls_tolerance",
        "noslip_iterations",
        "gravity",
    ):
        setattr(m.opt, attr, getattr(source.opt, attr))
    return w


class Camera:
    def __init__(self, w, width=672, height=376):
        self.w = w
        self.d = w.reset()
        self.eye = w.m.camera("head_camera_left").id
        w.m.vis.map.znear = 0.025 / w.m.stat.extent
        w.m.vis.map.zfar = 100 / w.m.stat.extent
        self.r = mj.Renderer(w.m, width=width, height=height, max_geom=6000)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0

    def _set(self, q):
        self.d.qpos[:] = q
        mj.mj_forward(self.w.m, self.d)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.r.close()


def preflight(pair):
    task, code = pair
    try:
        spec = setup(task, code)
        w = world(spec)
        if not code.startswith("demo_"):
            scene.checker(w)
        return dict(
            task=task,
            scene=code,
            ok=True,
            hz=round(1 / w.m.opt.timestep),
            xml_sha256=spec["locoman"]["xml_sha256"],
        )
    except Exception as exc:
        return dict(task=task, scene=code, ok=False, error=f"{type(exc).__name__} {exc}"[:340])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    train = [
        ("/".join(Path(entry["scene"]).parts[2:4]), f"demo_{int(k):06d}")
        for k, entry in training_resets().items()
    ]
    todo = train + cases()
    results = []
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(preflight, todo):
            results.append(row)
            if not row["ok"]:
                print(row, flush=True)
            if len(results) % 100 == 0:
                print(len(results), len(todo), flush=True)
    save(a.out, results)
    errors = sum(not item["ok"] for item in results)
    print("total", len(results), "errors", errors, flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
