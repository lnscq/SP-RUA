"""Assemble floating-base humanoids with articulated hands from public models."""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PARTY = ROOT / "vendor/partymimic"
ASSETS = PARTY / "assets/rp1_dh116s"
XML = ASSETS / "mjcf/rp1_dh116s.xml"
URDF = ASSETS / "urdf/rp1_dh116s.urdf"
DEPLOY = PARTY / "checkpoints/rp1_dh116s.yaml"
FINGERS = tuple(
    s + "_finger" + i
    for s in ("L", "R")
    for i in ("11", "12", "13", "21", "22", "31", "32", "41", "42", "51", "52")
)
DT = 0.02
SUBSTEPS = 10
MU = "1 0.005 0.0001"
HAND_CONTACT = dict(solref="0.008 1", solimp="0.92 0.98 0.001 0.5 2")
COLLISION = dict(condim="4", friction=MU, contype="1", conaffinity="1")


def vec(a):
    return " ".join(f"{x:.12g}" for x in a)


def rp1_config():
    if not DEPLOY.is_file():
        raise FileNotFoundError("Missing RP1 inputs. Run python scripts/prepare.py rp1")
    return yaml.safe_load(DEPLOY.read_text())


def _drive(name):
    # Reflected rotor inertia and effort limits for PartyMimic's RP1 actuators.
    if name.startswith("waist") or any(s in name for s in ("hip_pitch", "hip_roll", "knee")):
        return 0.0290856, 140
    if "hip_yaw" in name or "shoulder_pitch" in name:
        return 0.00884, 55
    if "ankle" in name:
        return 0.006266268, 64
    return 0.00313313, 32


def _rp1(visual):
    cfg = rp1_config()
    doc = ET.parse(XML).getroot()
    doc.find("option").attrib.update(
        timestep=str(DT / SUBSTEPS),
        integrator="implicitfast",
        cone="elliptic",
        impratio="15",
        iterations="60",
        tolerance="1e-9",
    )
    asset = doc.find("asset")
    world = doc.find("worldbody")
    actuators = doc.find("actuator")
    actuators.clear()
    # All self collisions disabled per Sec. III-A, still collide with the world.
    doc.remove(doc.find("contact"))
    for elem in asset.findall("mesh"):
        if visual:
            elem.set("file", str((XML.parent / elem.get("file")).resolve()))
        else:
            asset.remove(elem)
    bodies = {b.get("name"): b for b in world.iter("body")}
    for b in bodies.values():
        for g in b.findall("geom"):
            if g.get("class") == "visual":
                if not visual:
                    b.remove(g)
                continue
            assert g.get("class") == "collision"
            g.attrib.update(condim="4", friction=MU, contype="0", conaffinity="1")
            if b.get("name").startswith(("L_", "R_")):
                g.attrib.update(HAND_CONTACT)
    for j in cfg["policy_joint_names"]:
        el = world.find(f".//joint[@name='{j}']")
        arm, limit = _drive(j)
        el.attrib.update(armature=str(arm), frictionloss="0.1")
        ET.SubElement(
            actuators,
            "position",
            name=j,
            joint=j,
            kp=str(cfg["joint_kp"][j]),
            kv=str(cfg["joint_kd"][j]),
            forcerange=f"-{limit} {limit}",
        )
    # Training MJCF fixes the finger links. Restore their actual axes and limits.
    urdf = ET.parse(URDF)
    for name in FINGERS:
        j = urdf.find(f"joint[@name='{name}']")
        assert j.get("type") == "revolute"
        b = bodies[j.find("child").get("link")]
        lo, hi = (j.find("limit").get(x) for x in ("lower", "upper"))
        ET.SubElement(
            b,
            "joint",
            name=name,
            type="hinge",
            axis=j.find("axis").get("xyz"),
            range=f"{lo} {hi}",
            armature="0.005",
            damping="0.06",
        )
        ET.SubElement(
            actuators,
            "position",
            joint=name,
            name=name,
            kp="6",
            kv="0.25",
            ctrlrange=f"{lo} {hi}",
            forcerange="-1.5 1.5",
        )
    for side, sign in (("L", 1), ("R", -1)):
        ET.SubElement(
            bodies[side + "_base_link"],
            "site",
            name=side + "_palm",
            pos=vec([0, sign * 0.028, 0.072]),
            size=".005",
            rgba="0 0 0 0",
            group="4",
        )
    if visual:
        for link in urdf.findall("link"):
            name = link.get("name")
            if not name.startswith(("L_", "R_")):
                continue
            mesh = link.find("visual/geometry/mesh")
            file = (URDF.parent / mesh.get("filename")).resolve()
            ET.SubElement(asset, "mesh", name=name, file=str(file))
            ET.SubElement(
                bodies[name],
                "geom",
                mesh=name,
                **{"class": "visual"},
                rgba=".25 .30 .35 1" if "base" in name else ".78 .86 .89 1",
            )
    return doc


def scene_xml(scene, visual=False):
    """SI units, z up. Object position is the initial world-frame center of its OBB."""
    robot = scene.get("robot", "rp1_dh116s")
    if robot == "g1_o6":
        from . import g1_o6

        doc = g1_o6.build(visual, MU, DT / SUBSTEPS)
    elif robot == "rp1_dh116s":
        doc = _rp1(visual)
    else:
        raise ValueError(f"unknown robot {robot!r}")
    if "locoman" in scene:
        from .locoman.scene import assemble

        return assemble(doc, scene, visual)
    world = doc.find("worldbody")
    ET.SubElement(
        world, "geom", name="floor", type="plane", size="0 0 .1", rgba=".82 .86 .90 1", **COLLISION
    )
    for name, item in scene.get("objects", {}).items():
        body = ET.SubElement(
            world, "body", name=name, pos=vec(item["xyz"]), quat=vec(item.get("quat", [1, 0, 0, 0]))
        )
        attr = {}
        if "mass" in item:
            ET.SubElement(body, "freejoint", name=name + "_free")
            attr["mass"] = str(item["mass"])
        ET.SubElement(
            body,
            "geom",
            name=name,
            type=item.get("type", "box"),
            size=vec(item["size"]),
            rgba=vec(item.get("rgba", [0.76, 0.55, 0.32, 1])),
            **COLLISION,
            **HAND_CONTACT,
            **attr,
        )
    return doc


@dataclass
class Profile:
    rest: np.ndarray  # (6,7), full FK pose, quaternion wxyz
    palm: np.ndarray  # (2,3), local to each wrist
    shoulder: np.ndarray  # (2,3), local to torso
    reach: np.ndarray
    toe: np.ndarray
    finger_hi: np.ndarray
    robot: str = "rp1_dh116s"
    reach_bound: float = 0.45


class World:
    def __init__(self, scene, visual=False, deploy=None):
        self.scene = scene
        self.robot = scene.get("robot", "rp1_dh116s")
        self.is_g1 = self.robot == "g1_o6"
        if self.is_g1:
            from . import g1_o6

            self.label = "Unitree G1 + LinkerHand O6"
            tracker = scene.get("tracker", "g1_sparse5")
            if tracker not in ("g1_sparse5", "g1_o6_grip", "g1_o6_base", "g1_o6_final"):
                raise ValueError(f"unknown G1 tracker {tracker!r}")
            self.deploy = g1_o6.DEPLOY.with_name(tracker + ".yaml")
            cfg, fingers, prefixes = g1_o6.CFG, g1_o6.FINGERS, ("lh_", "rh_")
            self.motor_type = g1_o6.O6Motor
        else:
            if scene.get("tracker", "rp1_dh116s") != "rp1_dh116s":
                raise ValueError("RP1 needs an RP1 controller")
            self.label = "RoboParty RP1 + DH116S"
            self.deploy = DEPLOY
            cfg, fingers, prefixes = rp1_config(), FINGERS, ("L_", "R_")
            self.motor_type = None
        if deploy is not None:
            self.deploy = Path(deploy).resolve()
        self.joints = tuple(cfg["policy_joint_names"])
        self.keypoints = tuple(cfg["motion"]["body_names"])
        self.fingers = fingers
        self.rest = np.array([cfg["default_joint_pos"][j] for j in self.joints])
        self.scale = np.array([cfg["action_scale"][j] for j in self.joints])
        doc = scene_xml(scene, visual)
        self.m = m = mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
        self.kp = np.array([m.body(n).id for n in self.keypoints])
        self.sites = np.array([m.site(n + "_palm").id for n in ("L", "R")])
        self.jid = np.array([m.joint(n).id for n in self.joints])
        self.fid = np.array([m.joint(n).id for n in fingers])
        self.q = m.jnt_qposadr[self.jid]
        self.v = m.jnt_dofadr[self.jid]
        self.fq = m.jnt_qposadr[self.fid]
        self.body_act = np.array([m.actuator(n).id for n in self.joints])
        self.finger_act = np.array([m.actuator(n).id for n in fingers])
        self.extra_act = np.setdiff1d(np.arange(m.nu), np.r_[self.body_act, self.finger_act])
        assert not len(self.extra_act) or "locoman" in scene
        assert m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
        assert m.neq == (10 if self.is_g1 else 0) and np.all(m.eq_type == mj.mjtEq.mjEQ_JOINT)
        assert not m.body_gravcomp[m.body_rootid == self.kp[0]].any()
        robot = m.body_rootid[m.geom_bodyid] == self.kp[0]
        active = (m.geom_contype | m.geom_conaffinity) != 0
        assert np.allclose(m.geom_friction[active & robot], np.fromstring(MU, sep=" "))
        self.initial = m.qpos0.copy()
        self.initial[:3] = [*scene.get("root_xy", [0.0, 0.0]), 1.0]
        self.initial[self.q] = self.rest
        if "root_yaw" in scene:
            a = scene["root_yaw"] / 2
            self.initial[3:7] = [np.cos(a), 0, 0, np.sin(a)]
        if self.is_g1:
            # Level both soles exactly. The policy's normalization pose is pitched by -6 mrad.
            # Start clear of the object, even with the long O6 thumbs.
            for side, sign in (("left", 1), ("right", -1)):
                for axis, angle in (("ankle_pitch", -0.357), ("shoulder_roll", sign * 0.34)):
                    j = m.joint(f"{side}_{axis}_joint").id
                    self.initial[m.jnt_qposadr[j]] = angle
        d = self.reset()
        bottom, toe = [], []
        for i in self.kp[4:]:
            ids = np.flatnonzero((m.geom_bodyid == i) & (m.geom_conaffinity != 0))
            axes = d.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
            ext = np.abs(axes) * m.geom_size[ids, 1, None] + m.geom_size[ids, 0, None]
            bottom.append((d.geom_xpos[ids, 2] - ext[:, 2]).min())
            toe.append((d.geom_xpos[ids, 0] + ext[:, 0]).max() - d.xpos[i, 0])
        self.initial[2] -= min(bottom)
        if self.is_g1:
            # Resolve a 1 micron floor contact at t=0 for the support polygon.
            self.initial[2] -= 1e-6
        d = self.reset()
        palms, shoulders, reach = [], [], []
        for k, side in enumerate(("left", "right")):
            w, t = self.kp[k + 2], self.kp[1]
            palms.append(d.xmat[w].reshape(3, 3).T @ (d.site_xpos[self.sites[k]] - d.xpos[w]))
            s = d.body(side + "_shoulder_pitch_link").xpos
            shoulders.append(d.xmat[t].reshape(3, 3).T @ (s - d.xpos[t]))
            e = d.body(side + "_elbow_link").xpos
            reach.append(np.linalg.norm(s - e) + np.linalg.norm(e - d.xpos[w]))
        self.profile = Profile(
            self.poses(d),
            np.array(palms),
            np.array(shoulders),
            np.array(reach),
            np.array(toe),
            m.jnt_range[self.fid, 1],
            self.robot,
            0.37 if self.is_g1 else 0.45,
        )
        self.hand_ids = [
            set(i for i in range(m.nbody) if m.body(i).name.startswith(s)) for s in prefixes
        ]

    def reset(self):
        d = mj.MjData(self.m)
        d.qpos[:] = self.initial
        d.ctrl[self.body_act] = self.initial[self.q]
        mj.mj_forward(self.m, d)
        return d

    def poses(self, d):
        return np.column_stack((d.xpos[self.kp], d.xquat[self.kp]))
