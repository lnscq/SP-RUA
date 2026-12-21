"""Render recorded configurations in a separate, display-only model."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image

from .model import scene_xml, vec


def _look(scene):
    doc = scene_xml(scene, visual=True)
    vis, asset, world = (doc.find(k) for k in ("visual", "asset", "worldbody"))
    vis.find("global").attrib.update(azimuth="130", elevation="-15", fovy="41")
    ET.SubElement(vis, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(
        vis, "headlight", ambient=".38 .40 .45", diffuse=".43 .43 .43", specular=".12 .12 .12"
    )
    ET.SubElement(vis, "rgba", haze=".89 .93 .96 1")
    ET.SubElement(vis, "map", fogstart="2", fogend="8", znear=".01")
    ET.SubElement(
        asset,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        rgb1=".76 .85 .91",
        rgb2=".94 .96 .98",
        width="256",
        height="1024",
    )
    ET.SubElement(
        asset,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        rgb1=".81 .85 .89",
        rgb2=".81 .85 .89",
        mark="edge",
        markrgb=".70 .76 .81",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="floor_mat",
        texture="grid",
        texuniform="true",
        texrepeat="1 1",
        reflectance="0",
        specular=".06",
    )
    floor = world.find("geom[@name='floor']")
    floor.set("material", "floor_mat")
    floor.attrib.pop("rgba")
    ET.SubElement(
        world,
        "light",
        type="directional",
        pos="2 -2 4",
        dir="-.5 .65 -1",
        diffuse=".58 .55 .51",
        specular=".22 .22 .22",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        type="directional",
        pos="-1 1 3",
        dir=".5 -.45 -.65",
        diffuse=".28 .32 .42",
        specular=".24 .24 .24",
        castshadow="false",
    )
    for mat in asset.findall("material"):
        name = mat.get("name")
        if name == "floor_mat" or name.startswith(("lh_", "rh_")):
            continue
        color = ".87 .90 .92 1"
        if name == "black" or any(
            k in name for k in ("wrist", "ankle", "waist_roll", "elbow", "hip_yaw")
        ):
            color = ".19 .24 .30 1"
        elif "shoulder_roll" in name or "hip_roll" in name:
            color = ".06 .48 .55 1"
        mat.attrib.update(rgba=color, specular=".36", shininess=".36")
    if "box" in scene.get("objects", {}):
        body = world.find("body[@name='box']")
        x, y, z = scene["objects"]["box"]["size"]
        for pos, half, color in (
            ((0, 0, z + 0.0001), (0.018, y, 0.0002), ".99 .77 .45 1"),
            ((0, y + 0.0001, 0), (0.018, 0.0002, z), ".99 .77 .45 1"),
            ((0, -y - 0.0001, 0), (0.018, 0.0002, z), ".99 .77 .45 1"),
            ((x + 0.0001, 0, z * 0.52), (0.0002, min(0.055, y * 0.5), 0.028), ".98 .94 .85 1"),
        ):
            ET.SubElement(
                body,
                "geom",
                type="box",
                pos=vec(pos),
                size=vec(half),
                rgba=color,
                group="2",
                contype="0",
                conaffinity="0",
                mass="0",
            )
    return mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))


class Camera:
    def __init__(self, scene, width=640, height=480):
        self.m = _look(scene)
        self.d = mj.MjData(self.m)
        self.r = mj.Renderer(self.m, height=height, width=width)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.cam = mj.MjvCamera()
        self.xy = np.array(scene.get("root_xy", [0.0, 0.0]))

    def render(self, q, close=False, az=126, elev=-14, distance=None, focus=None):
        self.d.qpos[:] = q
        mj.mj_forward(self.m, self.d)
        if focus is None:
            if close:
                focus = self.d.body("box").xpos + [-0.05, 0, 0.04]
            else:
                focus = [q[0] + 0.15, q[1], 0.68]
        self.cam.lookat[:] = focus
        self.cam.distance = distance or (1.18 if close else 2.15)
        self.cam.azimuth = az
        self.cam.elevation = elev
        self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        return Image.fromarray(self.r.render())

    def close(self):
        self.r.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
