"""Floating-base Unitree G1 with two joint-coupled LinkerHand O6s."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from vendor.linker_motor.motor_v2 import HandMotorV2

ROOT = Path(__file__).resolve().parents[1]
G1 = ROOT / "vendor/mjlab_g1/xmls"
BARE = ROOT / "references/g1/unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf"
HAND = ROOT / "vendor/linker-sim-assets/hands/o6"
MOTOR = yaml.safe_load((HAND / "motor.yaml").read_text())
SDK = yaml.safe_load((HAND / "sdk_channels.yaml").read_text())
assert MOTOR["model"] == "geared-shaft-v2" and MOTOR["shafts"] == SDK["channels"]
FINGERS = tuple(n.format(S=s) for s in ("l", "r") for n in SDK["channels"])
# End of Unitree's bare wrist yaw mesh. No physical adapter measured.
MOUNT_M = 0.0415
DEFAULT_PROFILE = ROOT / "training/g1_profile.yaml"
DEPLOY = ROOT / "checkpoints/g1_sparse5.yaml"
CFG = yaml.safe_load(DEFAULT_PROFILE.read_text())


def _vec(v):
    return " ".join(f"{a:.12g}" for a in v)


def _limit(j):
    if "hip_roll" in j or "knee" in j:
        return 139
    if "hip_" in j or "waist_yaw" in j:
        return 88
    if "ankle_" in j or "waist_" in j:
        return 50
    if "wrist_pitch" in j or "wrist_yaw" in j:
        return 5
    return 25


def _attach(doc, wrist, bare, side, sign, visual, mu):
    name = wrist.get("name")
    for geom in list(wrist):
        if geom.get("mesh") == side + "_rubber_hand" or geom.get("name") in (
            side + "_palm",
            side + "_hand_collision",
            side + "_rubber_hand",
        ):
            wrist.remove(geom)
    # mjlab's wrist inertial includes the 170 g rubber hand. Read the bare wrist
    # so that replacing it with O6 adds exactly the mass of the new hand.
    inertial = bare.find(f"link[@name='{name}']/inertial")
    assert inertial.find("origin").get("rpy") == "0 0 0"
    I = inertial.find("inertia")
    wrist.find("inertial").attrib = dict(
        pos=inertial.find("origin").get("xyz"),
        mass=inertial.find("mass").get("value"),
        fullinertia=" ".join(I.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
    )
    hand = ET.parse(HAND / f"o6_{side}.xml").getroot()
    prefix = side[0] + "h_"
    assets = doc.find("asset")
    for item in hand.find("asset"):
        tag = item.tag
        if not visual and (tag != "mesh" or "_col_" not in item.get("name")):
            continue
        if "file" in item.attrib:
            item.set("file", str(HAND / item.get("file")))
        if tag in ("mesh", "texture"):
            item.set("name", prefix + item.get("name"))
        if tag == "material":
            item.set("texture", prefix + item.get("texture"))
        assets.append(item)
    root = hand.find("worldbody/body")
    # O6 +z runs along fingers, +x is palm normal, index is on -y (L) / +y (R).
    # In the neutral wrist frame the fingers point forward, thumbs up and palms inward.
    R = np.array([[0.0, 0.0, 1.0], [-sign, 0.0, 0.0], [0.0, -sign, 0.0]])
    root.set("quat", _vec(np.roll(Rotation.from_matrix(R).as_quat(), 1)))
    root.set("pos", _vec([MOUNT_M, 0.0, 0.0]))
    root.find("site").set("name", prefix + "wrist_mount")
    ET.SubElement(
        root,
        "site",
        name=side[0].upper() + "_palm",
        pos=".019 0 .072",
        size=".004",
        rgba="0 0 0 0",
        group="4",
    )
    for body in root.iter("body"):
        body.attrib.pop("gravcomp", None)
        assert body.find("inertial") is not None
        for j in body.findall("joint"):
            j.attrib.pop("class")
        for g in body.findall("geom"):
            show = g.attrib.pop("class").endswith("_visual")
            if show and not visual:
                body.remove(g)
                continue
            g.attrib.update(
                type="mesh",
                mesh=prefix + g.get("mesh"),
                contype="0",
                conaffinity="0" if show else "1",
                group="2" if show else "3",
            )
            if not show:
                g.attrib.update(name=body.get("name") + "_collision", friction=mu, condim="4")
    wrist.append(root)
    for a in hand.find("actuator"):
        a.set("name", a.get("joint"))
        doc.find("actuator").append(a)
    for eq in hand.find("equality"):
        assert eq.tag == "joint"
        doc.find("equality").append(eq)


def build(visual, mu, step):
    doc = ET.parse(G1 / "g1.xml").getroot()
    doc.set("model", "Unitree G1 + LinkerHand O6")
    doc.find("compiler").attrib.pop("meshdir")
    ET.SubElement(
        doc,
        "option",
        timestep=str(step),
        integrator="implicitfast",
        cone="elliptic",
        impratio="15",
        iterations="60",
        tolerance="1e-9",
    )
    ET.SubElement(ET.SubElement(doc, "visual"), "global", offwidth="1920", offheight="1200")
    doc.remove(doc.find("contact"))
    world = doc.find("worldbody")
    for p in world.iter("body"):
        for elem in list(p):
            if elem.tag in ("light", "camera") or (
                elem.tag == "geom" and elem.get("class") == "visual" and not visual
            ):
                p.remove(elem)
    asset = doc.find("asset")
    for mesh in asset.findall("mesh"):
        wrist = any(part in mesh.get("name") for part in ("wrist_pitch", "wrist_yaw"))
        if (not visual and not wrist) or "rubber_hand" in mesh.get("name"):
            asset.remove(mesh)
        else:
            mesh.set("file", str(G1 / "assets" / mesh.get("file")))
    # Use Unitree's own collision hulls for both wrist links instead of the
    # single mjlab capsule overlapping the replacement hand's mounting plane.
    for side in ("left", "right"):
        pitch = world.find(f".//body[@name='{side}_wrist_pitch_link']")
        pitch.remove(pitch.find(f"geom[@name='{side}_wrist_collision']"))
        for part in ("pitch", "yaw"):
            name = f"{side}_wrist_{part}_link"
            body = world.find(f".//body[@name='{name}']")
            mesh = ET.SubElement(
                body, "geom", name=name + "_collision", type="mesh", mesh=name, group="3"
            )
    for g in world.iter("geom"):
        if g.get("class") != "visual":
            g.attrib.update(contype="0", conaffinity="1", friction=mu, condim="4")
    act = ET.SubElement(doc, "actuator")
    ET.SubElement(doc, "equality")
    for name in CFG["policy_joint_names"]:
        j = world.find(f".//joint[@name='{name}']")
        kp, kd = CFG["joint_kp"][name], CFG["joint_kd"][name]
        limit = _limit(name)
        j.set("armature", str(kp / (20 * np.pi) ** 2))
        ET.SubElement(
            act,
            "position",
            name=name,
            joint=name,
            kp=str(kp),
            kv=str(kd),
            forcerange=f"-{limit} {limit}",
        )
    bare = ET.parse(BARE)
    for side, sign in (("left", 1), ("right", -1)):
        wrist = world.find(f".//body[@name='{side}_wrist_yaw_link']")
        _attach(doc, wrist, bare, side, sign, visual, mu)
    return doc


class O6Motor:
    """Two official geared-shaft-v2 controllers plus the per-step torque guard."""

    def __init__(self, world, data):
        m, ids, acts = world.m, world.fid, world.finger_act
        self.fq = world.fq
        self.fv = m.jnt_dofadr[ids]
        self.act = acts
        self.kp = m.actuator_gainprm[acts, 0]
        self.kd = -m.actuator_biasprm[acts, 2]
        self.guard = m.jnt_actfrcrange[ids, 1] - 1.0
        info = {k: np.tile(a, 2) if isinstance(a, list) else a for k, a in MOTOR.items()}
        damping = m.dof_damping[self.fv] + self.kd - info["output_damping"]
        for idx, driven in enumerate(m.eq_obj2id):
            follower = m.eq_obj1id[idx]
            damping[ids == driven] += m.dof_damping[m.jnt_dofadr[follower]] * m.eq_data[idx, 1] ** 2
        info["passive_damping"] = damping
        self.motor = HandMotorV2(data.qpos[self.fq], self.kp, *m.jnt_range[ids].T, info, m.opt.timestep)

    def decide(self, cmd):
        self.motor.decide(cmd)

    def step(self, data):
        q, v = data.qpos[self.fq], data.qvel[self.fv]
        drive = self.motor.step(q, v)
        torque = self.kp * (drive - q) - self.kd * v
        data.ctrl[self.act] = np.where(
            abs(torque) > self.guard,
            q + (self.kd * v + torque.clip(-self.guard, self.guard)) / self.kp,
            drive,
        )


def synergy(kind, amount):
    # SDK order: thumb flexion, thumb opposition, then index through little finger.
    shapes = {
        "open": [0.0] * 6,
        "brace": [0.0, 0.0, 0.14, 0.14, 0.14, 0.14],
        "wrap": [0.5, 1.15, 1.15, 1.15, 1.15, 1.15],
        "pinch": [0.45, 1.24, 0.72, 0.1, 0.1, 0.1],
        "hook": [0.18, 0.4, 1.28, 1.28, 1.28, 1.28],
        "point": [0.4, 1.0, 0.0, 1.0, 1.0, 1.0],
    }
    return np.asarray(shapes[kind]) * amount
