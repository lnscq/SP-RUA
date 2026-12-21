"""Render a complete local RUA archive, including unsuccessful rollouts, from recorded qpos."""

import argparse
import csv
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from s2b.locoman.freeze import checksum
from s2b.model import DT
from s2b.onboard.reflect import read
from s2b.rua import backend, batch, labels
from scripts.render import text
from scripts.render_lift import BG, FG, GREEN, MUTED, ORANGE, PANEL
from scripts.render_onboard import head, ticks, write_mp4
from scripts.verify_videos import probe

ATTEMPTS = {"raw": "示范初测", "probe": "参数探索", "iterate": "腕部修正", "pilot": "训练场试跑"}
FORMAL = (1280, 720)
TRAIN = (672, 428)
HOLD = 12


def catalog(root, kind):
    out = root / "videos"
    if kind in ("training", "all"):
        for group in ATTEMPTS:
            base = root / ("pilot" if group == "pilot" else "training/" + group)
            for path in sorted(base.glob("*/archive.npz")):
                yield path.parent, out / "training" / group / (path.parent.name + ".mp4"), group
    if kind in ("pass1", "all"):
        src = root / "pass1"
        batch.sealed(src)
        if not (src / "summary.json").is_file():
            raise ValueError("grade complete round before rendering it")
        for row in read(src / "schedule.json"):
            yield batch.folder(src, row), out / labels.video_name(row), "pass1"


def train_views(w, q, mode):
    loc = w.scene["locoman"]
    panel = Image.new("RGB", TRAIN, BG)
    draw = ImageDraw.Draw(panel)
    text(draw, 14, 402, ATTEMPTS[mode], 18, GREEN, True)
    text(draw, 108, 402, labels.key(loc["task"]) + "   " + labels.title(loc["task"]), 15, FG)
    with backend.Camera(w) as lens:
        for i in ticks(len(q), 5):
            frame = panel.copy()
            frame.paste(head(lens, q[i]), (0, 0))
            text(ImageDraw.Draw(frame), 658, 402, f"{i * DT:05.2f} s", 17, FG, True, "rm")
            yield frame


def full_views(w, q, src):
    loc = w.scene["locoman"]
    task = loc["task"]
    result = read(src / "result.json")
    program = read(src / "plan/decision.json")
    routing = "相对接触技能" if program["route"] == "relative" else "示范检索与跟踪"
    hue = GREEN if result["status"] == "success" else ORANGE
    timing = read(src / "complete.json")
    azimuth = np.degrees(w.scene["root_yaw"])
    body = gaussian_filter1d(q[:, :3], 18, axis=0, mode="nearest")
    body[:, 2] = np.clip(0.55 * body[:, 2] + 0.28, 0.45, 0.75)
    yaw = w.scene["root_yaw"]
    body[:, :2] += 0.34 * np.array([np.cos(yaw), np.sin(yaw)])
    base = Image.new("RGB", FORMAL, BG)
    d = ImageDraw.Draw(base)
    text(d, 26, 43, labels.key(task) + "    " + labels.title(task), 28, FG, True)
    text(d, 1253, 42, labels.category(task) + "     /     " + loc["scene"], 21, GREEN, True, "rm")
    d.line((25, 80, 1255, 80), fill="#345166", width=2)
    text(d, 26, 109, "全身回放", 19, FG, True)
    text(d, 131, 109, "仅供评测后查看", 15, MUTED)
    text(d, 583, 109, "机载左目回放", 19, FG, True)
    text(d, 1254, 109, "Unitree G1   /   LinkerHand O6   /   Qwen3-VL-8B", 16, MUTED, False, "rm")
    d.rounded_rectangle((582, 523, 1254, 645), radius=12, fill=PANEL)
    for i, label in enumerate(["策略", "计时", "进度"]):
        text(d, 605, 548 + 36 * i, label, 17, MUTED)
    text(d, 678, 547, routing + "   /   " + program["program"], 19, FG, True)
    text(d, 1254, 677, "LocoMan-Base     •     本地 Pass@1", 17, MUTED, False, "rm")
    steps = result["criteria"]["step_results"]
    n = result["control_steps"]
    cam = mj.MjvCamera()
    cam.azimuth = azimuth + 61.0
    cam.elevation = -17.0
    cam.distance = 2.56
    with backend.Camera(w, 536, 510) as orbit, backend.Camera(w) as eye:
        for i in ticks(n + 1, 4):
            frame = base.copy()
            t = i * DT
            cam.lookat[:] = body[i]
            orbit._set(q[i])
            orbit.r.update_scene(orbit.d, camera=cam, scene_option=orbit.opt)
            frame.paste(Image.fromarray(orbit.r.render()), (26, 135))
            frame.paste(head(eye, q[i]), (582, 135))
            d = ImageDraw.Draw(frame)
            text(d, 678, 584, f"{t:05.2f} s    /    {loc['seconds']:.0f} s", 18, FG)
            text(d, 1233, 584, "侧倾观测" if i < timing["scan"] else "执行与保持", 17, MUTED, False, "rm")
            reached = sum(s["elapsed"] is not None and s["elapsed"] <= t + 1e-8 for s in steps)
            text(d, 678, 620, f"{reached} / {len(steps)}   个原子步骤", 18, FG)
            if i < n:
                msg = "成功条件需维持到时限" if result["persistent"] else "按原任务判据验收"
                text(d, 26, 677, msg, 18, MUTED)
            else:
                outcome = (
                    "完成任务"
                    if result["status"] == "success"
                    else ("到时未完成" if result["reason"] == "timeout" else "未完成")
                )
                text(d, 26, 677, outcome + f"     /     {result['completed']} 步达成", 20, hue, True)
            d.rectangle((26, 700, 1254, 705), fill=PANEL)
            d.rectangle((26, 700, 26 + 1228 * i / max(1, n), 705), fill=GREEN if i < n else hue)
            yield frame
        for _ in range(HOLD):
            yield frame


def render(job):
    src, dst, mode = job
    start = time.monotonic()
    meta = dst.with_suffix(".json")
    digest = checksum(src / "archive.npz")
    if meta.exists() and dst.exists():
        record = read(meta)
        if record["source"] != digest or record["mp4"] != checksum(dst):
            raise ValueError(f"different file {dst}")
        return str(dst), 0
    with np.load(src / "archive.npz", allow_pickle=False) as data:
        q = data["qpos"]
    w = backend.world(read(src / "environment.json"))
    if mode == "pass1":
        result = read(src / "result.json")
        if not read(src / "rescore.json")["matched"]:
            raise ValueError("verify score before render")
        n = result["control_steps"]
        size, fps, hold, generator = FORMAL, 12.5, HOLD, full_views(w, q, src)
    else:
        n = len(q) - 1
        size, fps, hold, generator = TRAIN, 10, 0, train_views(w, q, mode)
    count = write_mp4(dst, size, fps, generator)
    batch.atomic(
        meta,
        dict(
            source=digest,
            mp4=checksum(dst),
            mode=mode,
            size=size,
            fps=fps,
            frames=count,
            end_hold_frames=hold,
            source_ticks=n,
        ),
    )
    return str(dst), round(time.monotonic() - start, 1)


def validate(job):
    src, dst, mode = job
    entry = read(dst.with_suffix(".json"))
    if (
        entry["source"] != checksum(src / "archive.npz")
        or entry["mp4"] != checksum(dst)
        or entry["mode"] != mode
    ):
        raise ValueError(f"wrong source {dst}")
    spec = probe(dst)
    if (
        spec["codec_name"] != "h264"
        or [spec["width"], spec["height"]] != entry["size"]
        or int(spec["nb_frames"]) != entry["frames"]
        or Fraction(spec["avg_frame_rate"]) != entry["fps"]
    ):
        raise ValueError(f"wrong encoding {dst}")
    duration = float(spec["duration"])
    if mode == "pass1":
        n = read(src / "result.json")["control_steps"]
    else:
        with np.load(src / "archive.npz", allow_pickle=False) as data:
            n = len(data["qpos"]) - 1
    if (
        entry["source_ticks"] != n
        or abs(duration - entry["end_hold_frames"] / entry["fps"] - n * DT) > 2.1 / entry["fps"]
    ):
        raise ValueError(f"truncated {dst}")
    return dict(
        file=str(dst),
        mode=mode,
        duration_s=round(duration, 4),
        fps=entry["fps"],
        frames=entry["frames"],
        bytes=dst.stat().st_size,
        sha256=entry["mp4"],
        trajectory_sha256=entry["source"],
        decoded=True,
    )


def verify(root, jobs, workers, kind):
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(validate, jobs))
    for item in rows:
        item["file"] = str(Path(item["file"]).relative_to(root / "videos"))
    dest = root / "videos" / ("index.csv" if kind == "all" else kind + ".csv")
    with dest.with_suffix(".part").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dest.with_suffix(".part").replace(dest)
    print(
        "decoded",
        len(rows),
        "videos",
        sum(r["frames"] for r in rows),
        "frames",
        sum(r["bytes"] for r in rows),
        "bytes",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/rua"))
    parser.add_argument("--kind", choices=("pass1", "training", "all"), default="all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if not 0 <= a.shard < a.shards:
        raise ValueError("invalid shard")
    jobs = list(catalog(a.root, a.kind))
    if a.verify:
        if a.shards != 1 or a.limit:
            raise ValueError("verify a complete catalog")
        return verify(a.root, jobs, a.workers, a.kind)
    jobs = jobs[: a.limit][a.shard :: a.shards]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, item in enumerate(as_completed([pool.submit(render, job) for job in jobs]), 1):
            print(i, len(jobs), *item.result(), flush=True)


if __name__ == "__main__":
    main()
