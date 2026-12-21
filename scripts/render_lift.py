"""Render a synchronized body, grasp and height view from an accepted physical rollout."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scripts.render import text, movie
from s2b.visual import Camera
from s2b.verify import _angles
from s2b.model import ROOT
from s2b.curves import rot, smooth

BG = "#0c1823"
PANEL = "#172b39"
FG = "#f3f7fb"
MUTED = "#b5c8d4"
GREEN = "#5de2c0"
ORANGE = "#ffae73"
POINT = "#006688"
REF = "#e27136"


def project(cam, points, sz):
    a, b = cam.r.scene.camera
    o = (a.pos + b.pos) * 0.5
    dp = points - o
    focal = sz[1] * a.frustum_near / (a.frustum_top - a.frustum_bottom)
    uv = np.stack((dp @ np.cross(a.forward, a.up), -dp @ a.up), axis=-1)
    return uv * focal / (dp @ a.forward)[:, None] + np.asarray(sz) / 2


def overlay(im, camera, ref, act):
    canvas = im.resize((im.width * 2, im.height * 2))
    draw = ImageDraw.Draw(canvas)
    for points, col, mode in ((ref, REF, 0), (act, POINT, 1)):
        center = points[1, :3]
        end = center + rot(points[1, 3:]).apply([0.0, 0.0, 0.14])
        xy = project(camera, np.vstack([points[:, :3], end]), canvas.size)
        x, y = xy[1]
        a, b = xy[-1]
        draw.line((x, y, a, b), fill=col, width=4)
        draw.ellipse((a - 4, b - 4, a + 4, b + 4), fill=col)
        for x, y in xy[:-1]:
            r = 13 if not mode else 8
            if mode:
                draw.ellipse((x - r, y - r, x + r, y + r), fill=col, outline="#ffffff", width=2)
            else:
                draw.ellipse((x - r, y - r, x + r, y + r), outline=col, width=4)
    return canvas.resize(im.size, resample=Image.Resampling.LANCZOS)


def main(folder, preview=False):
    d = folder / "accepted"
    plan = json.loads((d / "plan.json").read_text())
    check = json.loads((d / "replay.json").read_text())
    comp = json.loads((d / "compile.json").read_text())
    if not check["passed"]:
        raise ValueError("video requires independently verified success")
    metrics = check["metrics"]
    scene = plan["scene"]
    tag = (
        "Unitree G1   /   LinkerHand O6"
        if scene.get("robot") == "g1_o6"
        else "RoboParty RP1   /   DH116S"
    )
    target = plan["goal"]["lift"] * 100
    mass = scene["objects"]["box"]["mass"]
    with np.load(d / "rollout.npz", allow_pickle=False) as npz:
        o = dict(npz)
    t = o["time"]
    n = len(t)
    height = (o["object"][:, 2] - o["object"][0, 2]) * 100
    angle = _angles(o["object"][:, 3:])
    t0, t1 = comp["phases"]["lift"]
    goal = target * smooth((t - t0) / (t1 - t0))
    # Measured total vertical force on the box, trailing 100 ms.
    force = o["force"][:, :, 2].sum(axis=1)
    fps = 25
    frames = [0, round(t0 * 50), n - 1] if preview else [*range(0, n - 1, 2), n - 1]
    fname = folder / "lift.mp4"
    proc = None if preview else movie(fname, 1600, 1000, fps)
    root_x = scene["root_xy"][0]
    yspan = target * 1.13
    with Camera(scene, 750, 744) as full, Camera(scene, 766, 454) as hand:
        try:
            for i in frames:
                last = i == n - 1
                im = Image.new("RGB", (1600, 1000), BG)
                d = ImageDraw.Draw(im)
                text(d, 32, 48, "六点跟踪与双手抱箱", 36, FG, True)
                text(d, 405, 51, tag, 26, GREEN, True)
                text(
                    d,
                    1569,
                    51,
                    f"{mass:g} kg    ·    MuJoCo 4.0    ·    500 Hz",
                    23,
                    MUTED,
                    False,
                    "rm",
                )
                d.rounded_rectangle((32, 96, 782, 158), 12, fill=PANEL)
                d.rounded_rectangle((802, 96, 1568, 158), 12, fill=PANEL)
                text(d, 50, 126, "全身平衡", 25, FG, True)
                for x, lab, col in [(511, "六点目标", ORANGE), (651, "实测", GREEN)]:
                    d.ellipse(
                        (x, 119, x + 14, 133), outline=col, width=3, fill=col if col == GREEN else None
                    )
                    text(d, x + 24, 126, lab, 21, FG)
                text(d, 820, 126, "手指接触", 25, FG, True)
                text(d, 1548, 126, "摩擦夹持    /    无焊接", 22, MUTED, False, "rm")
                img = full.render(
                    o["qpos"][i], az=129, elev=-11, distance=2.30, focus=[root_x + 0.157, 0, 0.655]
                )
                im.paste(overlay(img, full, o["ref"][i], o["actual"][i]), (32, 168))
                obj = o["object"][i, :3]
                view = hand.render(
                    o["qpos"][i], az=235, elev=-21, distance=1.0, focus=obj + [-0.048, 0, 0.047]
                )
                im.paste(view, (802, 168))
                d.rounded_rectangle((802, 632, 1568, 912), 14, fill=PANEL)
                text(d, 821, 664, "箱体抬升", 24, FG, True)
                text(d, 1546, 664, f"目标 {target:g} cm", 21, ORANGE, False, "rm")
                x0, x1, y0, y1 = 828, 1542, 698, 811
                xs = x0 + (x1 - x0) * t / t[-1]
                yy = lambda y: y1 - (y1 - y0) * y / yspan
                for tick in [0.0, target / 2, target]:
                    d.line((x0, yy(tick), x1, yy(tick)), fill="#35505f", width=1)
                gt = list(zip(xs, yy(goal)))
                for j in range(0, len(gt) - 1, 6):
                    d.line(gt[j : j + 4], fill=ORANGE, width=3)
                d.line(list(zip(xs[: i + 1], yy(height[: i + 1]))), fill=GREEN, width=4)
                d.ellipse((xs[i] - 5, yy(height[i]) - 5, xs[i] + 5, yy(height[i]) + 5), fill=GREEN)
                d.line((xs[i], y0, xs[i], y1), fill="#8bb1bf", width=1)
                zforce = force[max(0, i * 10 - 50) : i * 10].mean() if i else 0.0
                vals = [
                    ("当前高度变化", f"{height[i]:.2f} cm"),
                    ("当前倾角", f"{angle[i]:.2f}°"),
                    ("双手竖直合力", f"{zforce:.2f} N"),
                ]
                for x, (key, v) in zip([826, 1090, 1328], vals):
                    text(d, x, 843, key, 20, MUTED)
                    text(d, x, 881, v, 27, GREEN if x == 826 else FG, True)
                phase = next(
                    (p["op"] for p in plan["phases"] if comp["phases"][p["name"]][1] >= t[i] - 1e-10),
                    "wait",
                )
                phase = (
                    "稳定抱持"
                    if t[i] > t1
                    else "双臂抬升"
                    if t[i] >= t0
                    else ("静止与预压" if phase == "wait" else "双臂接近与夹持")
                )
                if last:
                    msg = f"独立复算通过     ·     稳态抬升 {metrics['final_lift_m'] * 100:.2f} cm     ·     最大倾角 {metrics['peak_object_tilt_deg']:.2f}°     ·     最大掌部滑移 {metrics['contact_slip_m'] * 1000:.2f} mm"
                else:
                    msg = f"{phase}     /     视觉 Agent 生成 DSL     →     50 Hz Sparse5     →     物理接触检验"
                text(d, 35, 953, msg, 23, GREEN if last else FG, last)
                text(d, 1565, 953, f"{t[i]:.2f} s   /   {t[-1]:.2f} s", 23, MUTED, False, "rm")
                if last:
                    im.save(folder / "lift.png")
                if preview:
                    im.save(ROOT / f".local/lab/preview_{i:03}.png")
                elif proc is not None:
                    buf = im.tobytes()
                    for _ in range(12 if i == 0 else 42 if last else 1):
                        proc.stdin.write(buf)
        finally:
            if proc is not None:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("ffmpeg could not write video")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--folder", type=Path, default=ROOT / "results/g1_vlm_lift")
    a.add_argument("--preview", action="store_true")
    opt = a.parse_args()
    main(opt.folder, opt.preview)
