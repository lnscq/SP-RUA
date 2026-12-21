"""Read the pinned LocoMan assets and keep task physics separate from robot actuation."""

import sys
from enum import IntEnum
from hashlib import sha256
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from s2b.model import ROOT, vec, World

LOC = ROOT / "vendor/LocoMan"
DATA = LOC / "data/eval_tasks_six_categories"
sys.path.insert(0, str(LOC))
from eval.sync_eval_mujoco.dataset import profiles
from eval.sync_eval_mujoco.dataset_timeouts import load_task_timeouts
from eval.sync_eval_mujoco_gr00t.scoring import checker_for, validate_progress
from eval.sync_eval_mujoco.tasks import task51, _primitives


class _EnumCompat:
    # In MuJoCo 4, enum == np.int32 and np.int32 == enum can disagree.
    # Tuple membership in task51 uses the former. Preserve every integer tag.
    mjtGeom = IntEnum("mjtGeom", {k: int(v) for k, v in mj.mjtGeom.__members__.items()})

    def __getattr__(self, name):
        return getattr(mj, name)


if np.int32(4) not in (mj.mjtGeom.mjGEOM_ELLIPSOID,):
    task51.mujoco = _primitives.mujoco = _EnumCompat()

TASKS = dict(
    lid="Upper-Body-Manipulation/task2",
    kick="Lower-Body-Control/task3",
    cart="Whole-Body-Coordination/task6",
    drawer="Long-Horizon-Execution/task6",
    pick="Upper-Body-Manipulation/task4",
)
CHINESE = dict(
    lid="合上笔记本电脑",
    kick="踢球入门",
    cart="推车入库",
    drawer="拉开上层抽屉并放入罐子",
    pick="拿起圆柱放进盒中",
)
DEFAULT = "g1_o6_grip"
WARMUP = 20


def xml_path(task, scene):
    if scene not in ("scene_00", "scene_01", "scene_10", "scene_13"):
        raise ValueError("unknown scene")
    return DATA / TASKS[task] / scene / "scene_43dof.xml"


def definition(task, scene="scene_10", tracker=DEFAULT):
    path = xml_path(task, scene)
    name = TASKS[task]
    profile = profiles(DATA)[name]
    base = ET.parse(path).find(".//body[@name='pelvis']")
    xy = np.fromstring(base.get("pos"), sep=" ")[:2]
    quat = Rotation.from_quat(np.fromstring(base.get("quat"), sep=" "), scalar_first=True)
    yaw = float(quat.as_euler("xyz")[2])
    duration = load_task_timeouts(DATA, "sonic_1_1")["seconds"][name]
    return dict(
        robot="g1_o6",
        tracker=tracker,
        root_xy=xy.tolist(),
        root_yaw=yaw,
        locoman=dict(
            task=task,
            key=name,
            scene=scene,
            seconds=duration,
            instruction=profile["prompt"],
            xml_sha256=sha256(path.read_bytes()).hexdigest(),
            camera_sha256=profile["camera_sha256"],
        ),
    )


def assemble(doc, scene, visual):
    """Append every non-robot joint, actuator, collision, body and contact exclusion."""
    spec = scene["locoman"]
    path = xml_path(spec["task"], spec["scene"])
    src = ET.parse(path)
    if sha256(path.read_bytes()).hexdigest() != spec["xml_sha256"]:
        raise ValueError("scene changed")
    src_world = src.findall("worldbody")[1]
    src_assets = src.findall("asset")[1]
    world = doc.find("worldbody")
    cam = profiles(DATA)[spec["key"]]["camera"]
    eye = cam["cameras"]["head_camera_left"]
    h, w = cam["image_size"]
    f = eye["intrinsic_matrix"][1][1]
    assert (
        eye["intrinsic_matrix"][0][0] == f
        and eye["intrinsic_matrix"][0][2] == w / 2
        and eye["intrinsic_matrix"][1][2] == h / 2
    )
    torso = world.find(".//body[@name='torso_link']")
    ET.SubElement(
        torso,
        "camera",
        name="head_camera_left",
        pos=vec(eye["position_in_parent_m"]),
        quat=vec(eye["quaternion_wxyz_in_parent"]),
        fovy=str(np.degrees(2 * np.arctan(0.5 * h / f))),
    )
    if not visual:
        # Only omit massless appearance; all collision hulls and inertials stay.
        for body in src_world.iter("body"):
            for g in list(body.findall("geom")):
                if (
                    g.get("contype") == "0"
                    and g.get("conaffinity") == "0"
                    and (g.get("mass") in ("0", "0.0") or body.find("inertial") is not None)
                ):
                    body.remove(g)
        for g in src_world.iter("geom"):
            g.attrib.pop("material", None)
    meshes = {g.get("mesh") for g in src_world.iter("geom")}
    for el in src_assets:
        if not visual and (el.tag != "mesh" or el.get("name") not in meshes):
            continue
        if "file" in el.attrib:
            asset = (path.parent / el.get("file")).resolve()
            if not asset.is_relative_to(LOC):
                raise ValueError("non-local scene asset")
            el.set("file", str(asset))
        doc.find("asset").append(el)
    for x in src_world:
        world.append(x)
    for group in src.findall("contact"):
        doc.append(group)
    for group in src.findall("actuator")[1:]:
        doc.find("actuator").extend(group)
    if visual:
        doc.remove(doc.find("visual"))
        doc.append(src.find("visual"))
    return doc


def load(task, scene="scene_10", tracker=DEFAULT, visual=False, deploy=None):
    return World(definition(task, scene, tracker), visual=visual, deploy=deploy)


def checker(w):
    return checker_for(w.scene["locoman"]["key"])(w.m, hold_seconds=0.0, max_speed=0.05)


def audit(w):
    """Compare dynamics of the imported bodies/geoms to the source MJCF by name."""
    s = w.scene["locoman"]
    path = xml_path(s["task"], s["scene"])
    ref = mj.MjModel.from_xml_path(str(path))
    m = w.m
    a, b = mj.MjData(ref), mj.MjData(m)
    mj.mj_forward(ref, a)
    mj.mj_forward(m, b)
    root = ref.body("pelvis").id
    count = dict(bodies=0, colliders=0, joints=0)
    for j in range(1, ref.nbody):
        if ref.body_rootid[j] == root:
            continue
        i = m.body(ref.body(j).name).id
        for attr in (
            "body_mass",
            "body_gravcomp",
            "body_inertia",
            "body_ipos",
            "body_pos",
            "body_quat",
        ):
            np.testing.assert_allclose(getattr(m, attr)[i], getattr(ref, attr)[j], atol=1e-9)
        np.testing.assert_allclose(a.xpos[j], b.xpos[i], atol=1e-9)
        count["bodies"] += 1
    for j in range(ref.ngeom):
        if ref.body_rootid[ref.geom_bodyid[j]] == root or not (
            ref.geom_contype[j] or ref.geom_conaffinity[j]
        ):
            continue
        i = m.geom(ref.geom(j).name).id
        for attr in (
            "geom_size",
            "geom_type",
            "geom_friction",
            "geom_solref",
            "geom_solimp",
            "geom_condim",
            "geom_contype",
            "geom_conaffinity",
        ):
            np.testing.assert_allclose(getattr(m, attr)[i], getattr(ref, attr)[j], atol=1e-8)
        np.testing.assert_allclose(a.geom_xpos[j], b.geom_xpos[i], atol=1e-8)
        count["colliders"] += 1
    for j in range(ref.njnt):
        if ref.body_rootid[ref.jnt_bodyid[j]] == root:
            continue
        i = m.joint(ref.joint(j).name).id
        for attr in ("jnt_range", "jnt_type", "jnt_axis", "jnt_pos", "jnt_stiffness"):
            np.testing.assert_allclose(getattr(m, attr)[i], getattr(ref, attr)[j], atol=1e-9)
        for attr in ("damping", "armature", "frictionloss"):
            np.testing.assert_allclose(
                getattr(m, "dof_" + attr)[m.dof_jntid == i],
                getattr(ref, "dof_" + attr)[ref.dof_jntid == j],
                atol=1e-9,
            )
        np.testing.assert_allclose(a.joint(j).qpos, b.joint(i).qpos, atol=1e-9)
        count["joints"] += 1
    start = checker(w).evaluate(w.reset(), 0.0)
    assert validate_progress(start) == 0 and not start["success"]
    return dict(
        **s,
        verified=count,
        steps=start["total_atomic_steps"],
        persistent=bool(start.get("require_persistence")),
        source_timestep=ref.opt.timestep,
        adapted_timestep=m.opt.timestep,
        scene_actuators_inactive=m.nu - 41,
        robot_total_kg=float(m.body_subtreemass[w.kp[0]]),
    )


if __name__ == "__main__":
    from s2b.agent import save

    rows = {}
    for k in TASKS:
        rows[k] = audit(load(k))
        print(rows[k], flush=True)
    save(ROOT / "results/locoman/scene_audit.json", rows)
