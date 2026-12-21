"""Render two synchronized views strictly from logged robot AND environment states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from scripts.render import text, movie
from scripts.render_lift import overlay, BG, PANEL, FG, MUTED, GREEN, ORANGE
from s2b.agent import save
from s2b.locoman.audit import resolve
from s2b.locoman.live import DATA, sha
from s2b.locoman.scene import TASKS, CHINESE
from s2b.locoman.vision import Viewer

SIZE = (1600, 900)
FPS = 25
ORDER = tuple(TASKS)
TAGS = dict(
    examples="已保存的 Qwen 编排 · 人工接触提示",
    external="Qwen 编排 · 外部接触建议",
    supervised="Qwen 8B 自拟提示 · 未完成对照",
    calibration="人工标定 DSL",
    first_pass="Qwen 直接生成 DSL",
    library="Qwen 编排标定动作",
    guided="Qwen 编排标定动作 · 人工接触提示",
    numeric="Qwen 数值 DSL",
    native_control="人工标定 DSL · 原场景积分设置",
    guided_native="Qwen 标定动作与提示 · 原积分设置",
    native_motor="人工标定 DSL · O6 阻尼分配对照",
    transfer="冻结 DSL · 迁移测试",
    tracked="Qwen 参数 DSL · 视觉定位",
    control="对照实验",
    filtered="Qwen 参数 DSL · 物理筛选",
)
NOTES = dict(
    lid="右手与屏幕接触，跟踪铰链角度变化",
    kick="记录球心前进距离，按球心越过门线判定",
    cart="按原评分器检查车体中心，持续到时限",
    drawer="先拉开上层抽屉，再检查罐子是否进入",
    pick="先举起圆柱，再释放入盒并保持到时限",
)
STEPS = dict(
    lid=["合盖"],
    kick=["进球"],
    cart=["入库"],
    drawer=["抽屉拉开", "罐子入屉"],
    pick=["举起圆柱", "放入盒中"],
)
LABEL = dict(lid="屏幕闭合角度", kick="球心前进", cart="推车前进", drawer="抽屉拉出", pick="圆柱抬升")
PREVIEW = dict(
    lid=(0, 8.3, 9.5),
    kick=(0, 6.5, 10),
    cart=(0, 6, 10),
    drawer=(0, 7.5, 13.8),
    pick=(0, 9.5, 11.5, 13.7),
)


def frames_for(n):
    # Always include the last scored state, including an odd tick index.
    return [*range(0, n - 1, 2), n - 1]


def centers(task, o):
    focus = o["focus"][:, 0]
    pelvis = gaussian_filter1d(o["actual"][:, 0, :3], 19, axis=0, mode="nearest")
    full = np.array(pelvis)
    full[:, 2] = 0.67
    full[:, 1] *= 0.42
    if task == "kick":
        full[:, 0] += 0.38
        a = gaussian_filter1d(focus, 7, axis=0, mode="nearest")
        a[:, 0] -= 0.04
        a[:, 2] += 0.13
        return (full, 2.45, 59, -24), (a, 1.06, 70, -28)
    if task == "cart":
        full[:, 0] += 0.59
        a = gaussian_filter1d(focus, 9, axis=0, mode="nearest")
        a[:, 2] -= 0.055
        a[:, 0] -= 0.06
        return (full, 2.65, 38, -24), (a, 1.10, 43, -31)
    full[:, 0] += 0.17
    if task == "lid":
        return (full, 2.15, 78, -24), (np.tile([0.732, -0.084, 0.786], (len(full), 1)), 0.74, 69, -29)
    if task == "drawer":
        return (full, 2.16, 78, -24), (np.tile([0.641, -0.024, 0.487], (len(full), 1)), 0.9, 74, -32)
    return (full, 2.19, 88, -24), (np.tile([0.842, -0.057, 0.89], (len(full), 1)), 0.94, 138, -36)


def measurement(task, w, o):
    a = o["focus"][:, 0]
    if task == "lid":
        v = o["qpos"][:, w.m.joint("laptop001_display_hinge").qposadr[0]]
        return np.rad2deg(v - v[0]), "°"
    if task == "drawer":
        return o["qpos"][:, w.m.joint("drawer_upper_drawer_slide").qposadr[0]] * 100, " cm"
    k = 2 if task == "pick" else 0
    return (a[:, k] - a[0, k]) * 100, " cm"


def draw_frame(tag, task, scene, o, result, cameras, targets, values, unit, i):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    stamps = o["time"]
    t, last = stamps[i], i == len(stamps) - 1
    ok = result["status"] == "success"
    ix = ORDER.index(task) + 1
    text(d, 32, 47, f"{ix:02d}    {CHINESE[task]}", 35, FG, True)
    text(
        d,
        1566,
        47,
        "G1  +  LinkerHand O6     /     "
        + TAGS.get(tag, tag)
        + "     /     "
        + scene["locoman"]["scene"],
        24,
        GREEN,
        True,
        "rm",
    )
    for x, w in [(32, 744), (796, 772)]:
        d.rounded_rectangle((x, 92, x + w, 146), 11, fill=PANEL)
    text(d, 51, 117, "全身跟踪", 24, FG, True)
    for x, lab, color in [(506, "六点目标", ORANGE), (654, "实测", GREEN)]:
        d.ellipse((x, 111, x + 13, 124), outline=color, width=3, fill=color if color == GREEN else None)
        text(d, x + 22, 117, lab, 20, FG)
    text(d, 815, 117, "足部与球" if task == "kick" else "接触细节", 24, FG, True)
    text(
        d,
        1548,
        117,
        "Sparse5   /   50 Hz      ·      MuJoCo   /   %d Hz" % (50 * o["ctrl"].shape[1]),
        20,
        MUTED,
        False,
        "rm",
    )
    for j, (cam, (look, dist, az, el)) in enumerate(zip(cameras, targets)):
        view = cam.render(o["qpos"][i], look[i], dist, az, el)
        if not j:
            view = overlay(view, cam, o["ref"][i], o["actual"][i])
        im.paste(view, ((32, 156), (796, 156))[j])
    d.rounded_rectangle((796, 583, 1568, 816), 12, fill=PANEL)
    text(d, 818, 616, LABEL[task], 24, FG, True)
    text(d, 1546, 616, f"{values[i]:.1f}{unit}", 28, GREEN, True, "rm")
    low = min(0.0, values.min())
    high = max(1.0, values.max())
    x = 822 + 720 * stamps / stamps[-1]
    y = 725 - 70 * (values - low) / (high - low)
    for ty in [655, 690, 725]:
        d.line((822, ty, 1542, ty), fill="#344b5e", width=1)
    d.line(list(zip(x[: i + 1], y[: i + 1])), fill=GREEN, width=4)
    d.ellipse((x[i] - 5, y[i] - 5, x[i] + 5, y[i] + 5), fill=GREEN)
    steps = result["criteria"]["step_results"]
    offset = 819
    for name, step in zip(STEPS[task], steps):
        elapsed = step["elapsed"]
        reached = elapsed is not None and t >= elapsed - 1e-8
        caption = f"{name}   {elapsed:.2f} s" if reached else name + "   待完成"
        text(d, offset, 772, caption, 22, GREEN if reached else MUTED, reached)
        offset += 263
    if result["persistent"]:
        text(
            d,
            1546,
            772,
            "已保持至时限" if last and ok else "需保持至时限",
            21,
            GREEN if last and ok else MUTED,
            False,
            "rm",
        )
    extra = t > result["sim_seconds"] + 1e-8
    if last:
        count = int(round(result["normalized_score"] * len(steps)))
        msg = f"LocoMan   {'通过' if ok else '未通过'}     ·     原子目标 {count} / {len(steps)}     ·     {LABEL[task]}峰值 {values.max():.1f}{unit}"
        if extra:
            msg += f"     ·     {result['sim_seconds']:.2f} s 通过后继续观察"
        text(d, 34, 856, msg, 24, GREEN if ok else ORANGE, True)
    elif extra:
        text(
            d,
            34,
            856,
            f"已于 {result['sim_seconds']:.2f} s 通过     /     继续仿真观察物体最终位置，额外时段不计分",
            23,
            GREEN,
            True,
        )
    else:
        text(d, 34, 856, NOTES[task], 23, FG)
    text(d, 1566, 855, f"{t:05.2f} s   /   {stamps[-1]:05.2f} s", 23, MUTED, False, "rm")
    d.rectangle((32, 888, 1568, 892), fill=PANEL)
    d.rectangle((32, 888, 32 + 1536 * t / stamps[-1], 892), fill=GREEN)
    return im


def render(job):
    folder, dst, tag, preview, replace, follow = job
    folder = resolve(folder)
    if not (folder / "rollout.npz").is_file():
        print(folder, "no physical trace", flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    plan = json.loads((folder / "plan.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    scene = plan["scene"]
    task = scene["locoman"]["task"]
    info = dst.with_suffix(".json")
    digest = sha(folder / "rollout.npz")
    trajectory = folder / "rollout.npz"
    if follow and (folder / "follow_through.npz").exists():
        info_extra = json.loads((folder / "follow_through.json").read_text())
        assert info_extra["identical_prefix"] and info_extra["rollout_sha256"] == digest
        trajectory = folder / "follow_through.npz"
    data_sha = sha(trajectory)
    if dst.is_file() and info.is_file() and not (preview or replace):
        meta = json.loads(info.read_text())
        if (
            meta["rollout_sha256"] == digest
            and meta.get("video_data_sha256", digest) == data_sha
            and meta["video_sha256"] == sha(dst)
        ):
            print(dst, "already rendered", flush=True)
            return
        raise FileExistsError("video belongs to a different trace, choose another path")
    with np.load(trajectory, allow_pickle=False) as a:
        o = {k: a[k] for k in ("qpos", "focus", "time", "actual", "ref", "ctrl")}
    n = len(o["time"])
    assert len(o["qpos"]) == n
    assert n >= result["control_steps"] + 1
    if trajectory.name == "follow_through.npz":
        with np.load(folder / "rollout.npz") as src:
            for key in o:
                np.testing.assert_array_equal(src[key], o[key][: len(src[key])])
    else:
        assert n == result["control_steps"] + 1
    assert np.allclose(o["time"], np.arange(n) / 50)
    targets = centers(task, o)
    ids = (
        frames_for(n)
        if not preview
        else sorted(set([min(n - 1, int(t * 50)) for t in PREVIEW[task]] + [n - 1]))
    )
    tmp = dst.with_suffix(".partial.mp4")
    enc = None if preview else movie(tmp, *SIZE, FPS)
    t0 = time.monotonic()
    frames = 0
    try:
        with Viewer(scene, 744, 660) as full, Viewer(scene, 772, 416) as near:
            values, unit = measurement(task, full.w, o)
            for j, i in enumerate(ids):
                im = draw_frame(tag, task, scene, o, result, (full, near), targets, values, unit, i)
                if preview:
                    im.save(dst.with_name(f"{dst.stem}_{i:04d}.jpg"), quality=94)
                else:
                    buf = im.tobytes()
                    repeat = 12 if i == 0 else 38 if i == n - 1 else 1
                    if i == n - 1:
                        im.save(dst.with_suffix(".jpg"), quality=94)
                    for _ in range(repeat):
                        enc.stdin.write(buf)
                        frames += 1
                if j % 100 == 0:
                    print(dst.stem, j, len(ids), round(time.monotonic() - t0, 1), flush=True)
    finally:
        if enc is not None:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("ffmpeg failed")
    if not preview:
        meta = probe(tmp)
        assert int(meta["nb_frames"]) == frames
        tmp.replace(dst)
        save(
            info,
            dict(
                task=task,
                group=tag,
                scene=scene["locoman"]["scene"],
                status=result["status"],
                score=result["normalized_score"],
                sim_duration_s=result["sim_seconds"],
                ticks=[0, n - 1],
                stride=2,
                first_frame_repetitions=12,
                final_frame_repetitions=38,
                video=meta,
                rollout_sha256=digest,
                video_data_sha256=data_sha,
                video_sha256=sha(dst),
            ),
        )
        print(dst, "done", frames, flush=True)


def probe(path):
    return json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,nb_frames,avg_frame_rate,duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]


def join(paths, dst):
    from tempfile import NamedTemporaryFile

    if not all(p.is_file() for p in paths):
        raise FileNotFoundError("incomplete collection")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", suffix=".txt") as src:
        for p in paths:
            src.write("file '" + str(p.resolve()) + "'\n")
        src.flush()
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                src.name,
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(dst),
            ],
            check=True,
        )
    info = probe(dst)
    assert int(info["nb_frames"]) == sum(int(probe(p)["nb_frames"]) for p in paths)
    print(dst, info, flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--group", default="calibration")
    a.add_argument("--source", type=Path)
    a.add_argument("--out", type=Path)
    a.add_argument("--tasks", nargs="+", choices=TASKS, default=list(ORDER))
    a.add_argument("--workers", type=int, default=5)
    a.add_argument("--preview", action="store_true")
    a.add_argument("--replace", action="store_true")
    a.add_argument("--follow", action="store_true", help="include optional diagnostic follow-through")
    a.add_argument("--join", type=Path)
    opt = a.parse_args()
    source = opt.source or DATA / opt.group
    out = opt.out or DATA / "videos" / opt.group
    jobs = [
        (source / k, out / (k + ".mp4"), opt.group, opt.preview, opt.replace, opt.follow)
        for k in opt.tasks
    ]
    with ProcessPoolExecutor(min(len(jobs), opt.workers)) as pool:
        list(pool.map(render, jobs))
    if opt.join and not opt.preview:
        join([job[1] for job in jobs], opt.join)


if __name__ == "__main__":
    main()
