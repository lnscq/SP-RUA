"""Create a synchronized side-by-side video from actual, logged qpos arrays."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from s2b.visual import Camera
from s2b.model import ROOT
from s2b.verify import _angles

BACKGROUND = "#0f1d2a"
WHITE = "#f4f8fc"
PALE = "#bacbd8"
TEAL = "#58dfc4"
CORAL = "#ffac87"
CJK = Path("/usr/share/fonts/opentype/noto")


@lru_cache(None)
def font(size, bold=False):
    filename = "NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    return ImageFont.truetype(str(CJK / filename), size, index=2)


def text(draw, x, y, s, size=24, fill=WHITE, bold=False, anchor="lm"):
    draw.text((x, y), s, font=font(size, bold), fill=fill, anchor=anchor)


def movie(path, w, h, fps):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "fast",
            "-threads",
            "4",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def lift(folder, fast=False):
    base = folder / "outer_00/inner_00"
    dest = folder / "accepted"
    plan = json.loads((dest / "plan.json").read_text())
    start = json.loads((base.parent / "plan.json").read_text())
    metrics = [json.loads((p / "verify.json").read_text())["metrics"] for p in (base, dest)]
    logs = [dict(np.load(p / "rollout.npz")) for p in (base, dest)]
    angle = [_angles(o["object"][:, 3:]) for o in logs]
    assert np.array_equal(logs[0]["time"], logs[1]["time"])
    n = len(logs[0]["time"])
    fps = 25
    frames = [0, round(0.45 * n), n - 1] if fast else [*range(0, n - 1, 2), n - 1]
    with Camera(plan["scene"], 676, 570) as cam:
        enc = None if fast else movie(folder / "lift_comparison.mp4", 1440, 900, fps)
        try:
            for i in frames:
                final = i == n - 1
                t = logs[0]["time"][i]
                pic = Image.new("RGB", (1440, 900), BACKGROUND)
                draw = ImageDraw.Draw(pic)
                text(draw, 36, 46, "双手抱箱   /   视觉模型的四轮规划", 34, WHITE, True)
                text(
                    draw,
                    1404,
                    46,
                    "RP1 + DH116S     ·     1 kg     ·     MuJoCo 4.0",
                    24,
                    PALE,
                    False,
                    "rm",
                )
                for k, (x, log, accent, tag, program) in enumerate(
                    zip(
                        (34, 730),
                        logs,
                        (CORAL, TEAL),
                        ("首轮   /   未通过", "第四轮   /   通过"),
                        (start, plan),
                    )
                ):
                    draw.rounded_rectangle((x, 90, x + 675, 147), 12, fill="#1e3345")
                    text(draw, x + 18, 117, tag, 25, accent, True)
                    text(
                        draw,
                        x + 655,
                        117,
                        f"左腕偏航  {program['grip']['yaw_deg']}°",
                        23,
                        WHITE,
                        False,
                        "rm",
                    )
                    view = cam.render(
                        log["qpos"][i], az=111, elev=-13, distance=2.30, focus=[0.27, 0, 0.66]
                    )
                    pic.paste(view, (x, 155))
                    h = (log["object"][i, 2] - log["object"][0, 2]) * 100
                    tilt = angle[k][i]
                    if final:
                        h = metrics[k]["final_lift_m"] * 100
                        tilt = metrics[k]["peak_object_tilt_deg"]
                    text(draw, x + 6, 767, "最终抬升" if final else "当前抬升", 24, PALE)
                    text(draw, x + 127, 767, f"{h:.2f} cm", 28, WHITE, True)
                    text(draw, x + 345, 767, "最大倾角" if final else "当前倾角", 24, PALE)
                    text(draw, x + 466, 767, f"{tilt:.2f}°", 28, accent, True)
                draw.rounded_rectangle((34, 815, 1406, 821), 3, fill="#3c5265")
                draw.rounded_rectangle((34, 815, 34 + round(1372 * i / (n - 1)), 821), 3, fill=TEAL)
                if final:
                    label = "全程验收   /   最终方案双腕平均误差 %.2f cm，最大掌部滑移 %.2f mm" % (
                        metrics[1]["wrist_mean_error_m"] * 100,
                        metrics[1]["contact_slip_m"] * 1000,
                    )
                else:
                    name = (
                        "双手接近"
                        if t < 1.5
                        else "合拢手指"
                        if t < 2.3
                        else "抬升箱体"
                        if t < 4.1
                        else "稳定抱持"
                    )
                    label = f"{name}    ·    目标抬升 26 cm    ·    无黏附 / 无手臂及腿部 IK"
                text(draw, 36, 856, label, 23, PALE)
                text(
                    draw,
                    1404,
                    856,
                    f"{t:.2f} s    /    {logs[0]['time'][-1]:.2f} s",
                    23,
                    WHITE,
                    False,
                    "rm",
                )
                if final:
                    pic.save(folder / "lift_comparison.png")
                if fast:
                    pic.save(ROOT / f".local/lab/video_{i:03}.png")
                else:
                    repeat = 14 if i == 0 else 54 if final else 1
                    b = pic.tobytes()
                    for _ in range(repeat):
                        enc.stdin.write(b)
        finally:
            if enc is not None:
                enc.stdin.close()
                if enc.wait():
                    raise RuntimeError("encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "results/vlm_lift")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    lift(args.folder, args.preview)
