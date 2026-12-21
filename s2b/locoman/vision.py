"""Calibrated left-eye observations and separate external renderings."""

import mujoco as mj
import numpy as np
from PIL import Image

from s2b.model import ROOT, World
from .scene import TASKS, profiles, DATA


class Viewer:
    def __init__(self, scene, width=672, height=376):
        self.scene = scene
        self.w = World(scene, visual=True)
        self.m = self.w.m
        self.m.vis.map.znear = 0.025 / self.m.stat.extent
        self.m.vis.map.zfar = 100 / self.m.stat.extent
        self.d = self.w.reset()
        self.r = mj.Renderer(self.m, height=height, width=width, max_geom=6000)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.cam = mj.MjvCamera()
        self.eye = self.m.camera("head_camera_left").id
        self.profile = profiles(DATA)[scene["locoman"]["key"]]["camera"]["cameras"]["head_camera_left"]

    def _set(self, q):
        self.d.qpos[:] = q
        mj.mj_forward(self.m, self.d)

    def head(self, q, dest):
        self._set(q)
        self.r.update_scene(self.d, camera=self.eye, scene_option=self.opt)
        rgb = self.r.render()
        Image.fromarray(rgb).save(dest / "observation.png")
        self.r.enable_depth_rendering()
        try:
            depth = self.r.render()
        finally:
            self.r.disable_depth_rendering()
        np.savez_compressed(
            dest / "depth.npz",
            metres=depth,
            intrinsic=self.profile["intrinsic_matrix"],
            camera_xyz=self.d.cam_xpos[self.eye],
            camera_matrix=self.d.cam_xmat[self.eye].reshape(3, 3),
        )
        return rgb

    def render(self, q, focus, dist=2.5, az=130, el=-16):
        self._set(q)
        self.cam.lookat[:] = focus
        self.cam.distance = dist
        self.cam.azimuth = az
        self.cam.elevation = el
        self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        return Image.fromarray(self.r.render())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.r.close()


if __name__ == "__main__":
    from .scene import load

    for task in TASKS:
        out = ROOT / ".local/lab" / task
        out.mkdir(exist_ok=True)
        w = load(task)
        with Viewer(w.scene) as cam:
            cam.head(w.initial, out)
            cam.render(w.initial, [0.38, 0, 0.63], 2.25, 104, -19).save(out / "scene.png")
            print(task, "ok", flush=True)
