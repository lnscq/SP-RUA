"""Render all attempts, including failures, strictly from sealed simulator trajectories."""

import argparse
import multiprocessing
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.locoman.relocate import reset_translation
from s2b.locoman.scene import CHINESE
from s2b.locoman.vision import Viewer
from s2b.onboard.reflect import read
from scripts.render import text
from scripts.render_lift import BG, FG, GREEN, MUTED, ORANGE, PANEL, POINT, REF, overlay
from scripts.render_locoman import STEPS, centers

SIZE = (1360, 768)
TITLES = dict(first="初次尝试", round1="练习一轮", frozen="冻结技能库")
VIEWS = dict(
    home="原站位",
    left="左移 4 cm  ·  左转 5°",
    right="右移 4 cm  ·  右转 5°",
    back="后移 8 cm",
    front="前移 8 cm",
)
ACTIONS = dict(
    fold_down="合盖", kick="脚部推进", push="双手推行", pull="钩住把手拉开", carry="抓取搬运", sweep="拨入"
)
PHASES = dict(
    approach="步行接近",
    clearance="抬手准备",
    over="移至上方",
    engage="接近接触点",
    arc="沿弧线压下",
    flatten="压合",
    withdraw="撤手",
    both_palms="双掌接近推把",
    drive="向目标推进",
    above_grip="移至把手上方",
    draw="向后拉",
    unhook="松开把手",
    clear_grip="让出空间",
    raise_free_hand="抬起空闲手",
    cross_above="绕到后方",
    lower="下探",
    slide="拨动物体",
    release="松手",
    preshape="预张手指",
    outside="移至外侧",
    surround="环抱物体",
    grasp="合拢手指",
    lift="抬起手腕",
    transport="搬运",
    position="对准落点",
    observe="观察结果",
)


def write_mp4(file, size, fps, frames):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".working.mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{size[0]}x{size[1]}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for frame in frames:
            if frame.size != size:
                raise ValueError(f"image size mismatch {frame.size}")
            enc.stdin.write(frame.tobytes())
            count += 1
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    tmp.replace(file)
    return count


def head(view, q):
    view._set(q)
    view.r.update_scene(view.d, camera=view.eye, scene_option=view.opt)
    return Image.fromarray(view.r.render().copy())


def ticks(n, skip):
    return [*range(0, n - 1, skip), n - 1]


def practice(scene, qpos, diagnostic):
    with Viewer(scene, 504, 282) as cam:
        for i in ticks(len(qpos), 5):
            frame = Image.new("RGB", (504, 320), BG)
            frame.paste(head(cam, qpos[i]), (0, 0))
            draw = ImageDraw.Draw(frame)
            text(
                draw,
                12,
                301,
                "电机诊断" if diagnostic else "自主练习",
                17,
                ORANGE if diagnostic else GREEN,
                True,
            )
            text(draw, 102, 301, "机载回放   /   10 fps", 16, MUTED)
            text(draw, 492, 301, f"{i / 50:05.2f} s", 17, FG, True, "rm")
            yield frame


def label(motion, i):
    step = i - motion["scan_steps"]
    if step < 0:
        return "左右侧倾采集单目图像"
    for phase, times in motion["clock"].items():
        if step <= round(times[1] * 50):
            return PHASES.get(phase, phase)
    return "保持姿态"


def formal(src, scene, qpos):
    task = scene["locoman"]["task"]
    pose = src.parents[1].name
    motion = read(src / "motion.json")
    result = read(src / "result.json")
    with np.load(src / "display.npz") as data:
        trace = dict(data)
    look, dist, az, el = centers(task, trace)[0]
    n = len(trace["time"])
    title = CHINESE[task]
    variant = TITLES[src.name]
    displacement = scene["locoman"].get("translation")
    if displacement:
        noun = "操作对象" if displacement["kind"] == "source" else "目标"
        direction = dict(left="左移", right="右移", forward="前移", back="后移")[displacement["direction"]]
        caption = f"{noun}{direction} {np.linalg.norm(displacement['offset']) * 100:.0f} cm"
    else:
        caption = VIEWS[pose]
    plan = "  →  ".join(ACTIONS[f["action"]] for f in motion["features"]) or "规划未完成"
    outcome = result["status"] == "success"
    base = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(base)
    text(d, 30, 47, title, 34, FG, True)
    text(d, 1328, 48, variant + "    /    " + caption, 24, GREEN, True, "rm")
    d.line((30, 87, 1330, 87), fill="#345166", width=2)
    text(d, 30, 120, "全身回放", 23, FG, True)
    text(d, 149, 120, "仅供验收", 18, MUTED)
    for x, name, color in [(442, "目标", REF), (543, "实测", POINT)]:
        d.ellipse((x, 112, x + 15, 127), fill=color, outline=FG)
        text(d, x + 23, 120, name, 18, FG)
    text(d, 658, 120, "头部左目", 23, FG, True)
    text(d, 1330, 120, "G1   /   O6     •     Qwen3-VL-8B     •     Sparse5", 19, MUTED, False, "rm")
    d.rounded_rectangle((658, 540, 1330, 679), radius=12, fill=PANEL)
    text(d, 681, 568, "动作", 18, MUTED)
    text(d, 768, 568, plan, 21, FG, True)
    text(d, 681, 609, "阶段", 18, MUTED)
    text(d, 681, 651, "判据", 18, MUTED)
    with Viewer(scene, 602, 532) as body, Viewer(scene, 672, 376) as eye:
        for i in ticks(n, 2):
            frame = base.copy()
            full = body.render(qpos[i], look[i], dist, az, el)
            frame.paste(overlay(full, body, trace["ref"][i], trace["actual"][i]), (30, 147))
            frame.paste(head(eye, qpos[i]), (658, 147))
            d = ImageDraw.Draw(frame)
            text(d, 768, 609, label(motion, i), 21, FG)
            t = i / 50
            for j, (caption, step) in enumerate(
                zip(STEPS[task], result["criteria"]["step_results"], strict=True)
            ):
                stamp = step["elapsed"]
                reached = stamp is not None and t + 1e-8 >= stamp
                text(
                    d,
                    768 + 245 * j,
                    651,
                    caption + ("  已达成" if reached else "   …"),
                    20,
                    GREEN if reached else MUTED,
                    True,
                )
            if i == n - 1:
                message = "原验收器通过" if outcome else "原验收器未通过"
                if result["decision"]["planning_error"]:
                    message = "规划无法执行，按失败计"
                color = GREEN if outcome else ORANGE
            else:
                message = "动作结束后需保持至时限" if result["persistent"] else "LocoMan 原判据   /   50 Hz"
                color = FG
            text(d, 30, 717, message, 23, color, True)
            text(d, 1330, 717, f"{t:05.2f} s   /   {trace['time'][-1]:05.2f} s", 21, MUTED, False, "rm")
            d.rectangle((30, 745, 1330, 750), fill=PANEL)
            d.rectangle((30, 745, 30 + 1300 * i / max(1, n - 1), 750), fill=GREEN)
            yield frame
        for _ in range(24):
            yield frame


def render(job):
    src, dst, mode = job
    log = dst.with_suffix(".json")
    digest = checksum(src / "archive.npz")
    if dst.is_file() and log.is_file():
        prev = read(log)
        if prev["source"] == digest and prev["mp4"] == checksum(dst):
            return str(dst), 0
        raise ValueError(f"existing output has different source {src}")
    context = read(src / "environment.json")
    scene = context["scene"]
    with np.load(src / "archive.npz") as data:
        q = data["qpos"]
    start = time.monotonic()
    if mode == "formal":
        if not read(src / "rescore.json")["matched"]:
            raise ValueError("unverified test")
        size, fps, generator = SIZE, 25, formal(src, scene, q)
    else:
        size, fps, generator = (504, 320), 10, practice(scene, q, mode == "diagnostic")
    spec = scene["locoman"].get("translation")
    with reset_translation(spec) if spec else nullcontext():
        count = write_mp4(dst, size, fps, generator)
    save(
        log,
        dict(
            source=digest,
            mp4=checksum(dst),
            mode=mode,
            size=size,
            fps=fps,
            frames=count,
            end_hold_frames=24 if mode == "formal" else 0,
            source_ticks=len(q) - 1,
        ),
    )
    return str(dst), round(time.monotonic() - start, 1)


def catalog(root, kind):
    out = root / "videos"
    if not (root / "evaluation" / "sealed.json").is_file():
        raise ValueError("finish and seal evaluation first")
    if kind in ("practice", "all"):
        for base in ("train", "near_l", "near_r"):
            for src in sorted((root / base).glob("**/archive.npz")):
                rel = src.parent.relative_to(root)
                yield src.parent, (out / "practice" / rel).with_suffix(".mp4"), "practice"
    if kind in ("diagnostic", "all"):
        for src in sorted((root.parent / "rgb/first").glob("*/archive.npz")):
            yield src.parent, out / "diagnostic" / (src.parent.name + ".mp4"), "diagnostic"
    if kind in ("formal", "all"):
        for location in read(root / "evaluation" / "sealed.json")["trials"]:
            folder = root / location
            yield (
                folder,
                (out / "formal" / folder.relative_to(root / "evaluation")).with_suffix(".mp4"),
                "formal",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--kind", choices=["formal", "practice", "diagnostic", "all"], default="all")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--limit", type=int)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    opt = p.parse_args()
    jobs = list(catalog(opt.root, opt.kind))[: opt.limit]
    jobs.sort(key=lambda job: job[2] != "formal")
    if not 0 <= opt.shard < opt.shards:
        raise ValueError("invalid renderer shard")
    jobs = jobs[opt.shard :: opt.shards]
    if opt.preview:
        for folder, dst, mode in jobs:
            if mode != "formal":
                continue
            scene = read(folder / "environment.json")["scene"]
            with np.load(folder / "archive.npz") as data:
                q = data["qpos"]
            generator = formal(folder, scene, q)
            spec = scene["locoman"].get("translation")
            with reset_translation(spec) if spec else nullcontext():
                image = next(generator)
            dst.parent.mkdir(parents=True, exist_ok=True)
            image.save(dst.with_suffix(".png"))
            generator.close()
        return
    with ProcessPoolExecutor(opt.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(render, j) for j in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(i, len(jobs), *future.result(), flush=True)


if __name__ == "__main__":
    main()
