"""A fixed scene_00 reel for all 36 tasks, alongside the full denominators."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua import batch, labels
from scripts.render import font, text
from scripts.render_lift import BG, FG, GREEN, MUTED, ORANGE, PANEL
from scripts.render_onboard import write_mp4
from scripts.verify_videos import probe

SIZE = (1920, 1080)
FPS = 25
STEPS = FPS * 10
SAGE = "#89cec4"
BLUE = "#233c49"
cv2.setNumThreads(1)


def words(draw, x, y, s, w, size=26, fill=FG, bold=True):
    while size > 13 and draw.textlength(s, font=font(size, bold)) > w:
        size -= 1
    text(draw, x, y, s, size, fill, bold)


def src_frames(file):
    cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        raise OSError(f"missing film {file}")
    frames = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mark = read(file.with_suffix(".json"))
    if frames != mark["frames"] or checksum(file) != mark["mp4"]:
        raise ValueError("unverified input")
    try:
        sampled = -1
        for idx in np.linspace(0, frames - 1 - mark["end_hold_frames"], STEPS).round().astype(int):
            if idx > sampled:
                while sampled < idx:
                    if not cap.grab():
                        raise ValueError(f"cannot read {file}")
                    sampled += 1
                ok, img = cap.retrieve()
                if not ok or img.shape[:2] != (720, 1280):
                    raise ValueError("unexpected dual view")
                body = cv2.resize(img[135:645, 26:562], (338, 322), interpolation=cv2.INTER_AREA)
                eye = cv2.resize(img[135:511, 582:1254], (232, 130), interpolation=cv2.INTER_AREA)
                view = Image.fromarray(cv2.cvtColor(body, cv2.COLOR_BGR2RGB))
                left = Image.fromarray(cv2.cvtColor(eye, cv2.COLOR_BGR2RGB))
            yield view, left
    finally:
        cap.release()


def opening(stats, closing=False):
    canvas = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(canvas)
    text(d, 97, 102, "SP-RUA      /      LocoMan-Base      /      G1 + O6", 33, GREEN, True)
    text(d, 1822, 102, "Qwen3-VL-8B     ·     Sparse5     ·     MuJoCo 3.2.0", 27, MUTED, False, "rm")
    d.line((97, 162, 1822, 162), fill=BLUE, width=3)
    text(d, 93, 268, "完整任务成功率" if not closing else "相对技能的迁移范围", 60, FG, True)
    overall = stats["whole"]
    primary = stats["practiced_other_scenes"] if closing else overall
    text(d, 91, 453, f"{primary['pass_at_1']:.2%}", 128, GREEN, True)
    text(d, 100, 570, f"完成 {primary['success']} / {primary['n']} 场", 43, FG, True)
    text(d, 100, 644, "同五题的其他初始场景" if closing else "36 个任务，每题 20 个初始场景", 30, MUTED)
    text(d, 100, 693, "五个原练习场景已剔除" if closing else "每场只尝试一次，全程冻结策略", 30, MUTED)
    rows = (
        [
            (name, stats[k])
            for name, k in [
                ("全部场景", "whole"),
                ("扣除开发场景", "excluding_development"),
                ("同五题其他场景", "practiced_other_scenes"),
                ("其他 31 题", "other_tasks"),
            ]
        ]
        if closing
        else [(names[0], stats["category"][group]) for group, names in labels.GROUPS.items()]
    )
    for j, (name, item) in enumerate(rows):
        y = (333 + j * 111) if closing else (276 + j * 90)
        text(d, 842, y, name, 27, FG, True)
        d.rounded_rectangle((1090, y - 9, 1480, y + 9), radius=7, fill=BLUE)
        level = round(390 * item["pass_at_1"])
        if level >= 2:
            d.rounded_rectangle((1090, y - 9, 1090 + level, y + 9), radius=min(level // 2, 7), fill=GREEN)
        text(d, 1658, y, f"{item['success']} / {item['n']}", 26, MUTED, False, "rm")
        text(d, 1822, y, f"{item['pass_at_1']:.1%}", 30, FG, True, "rm")
    d.rounded_rectangle((93, 842, 1827, 970), radius=22, fill=PANEL)
    if closing:
        text(d, 126, 905, "五项练习覆盖的场景与其他任务难度不同。所有任务使用过官方训练示范。", 31, FG, True)
    else:
        text(
            d,
            126,
            905,
            "每题固定展示第 00 场。各段按全程等比例压缩至 10 秒，右侧数字统计全部 20 场。",
            31,
            FG,
            True,
        )
    return canvas


def chapter(root, group, records, summary):
    number = list(labels.GROUPS).index(group) + 1
    name = labels.GROUPS[group][0]
    page = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(page)
    whole = summary["category"][group]
    text(d, 49, 55, f"0{number}    /    " + name, 40, FG, True)
    text(d, 470, 58, group, 25, MUTED)
    text(
        d, 1868, 54, f"{whole['success']} / 120 场     ·     {whole['pass_at_1']:.2%}", 35, GREEN, True, "rm"
    )
    clips = []
    for i in range(6):
        task = group + f"/task{i + 1}"
        s = summary["task"][task]
        row = records[task]
        kind = "完整成功" if int(row["success"]) else "部分完成" if int(row["completed"]) else "未完成"
        tint = GREEN if int(row["success"]) else ORANGE if int(row["completed"]) else MUTED
        file = root / "videos" / row["video"]
        clips.append(src_frames(file))
        x = 44 + (i % 3) * 618
        y = 114 + (i // 3) * 441
        d.rounded_rectangle((x, y, x + 598, y + 421), radius=17, fill=PANEL)
        words(d, x + 16, y + 39, labels.key(task) + "   " + labels.title(task), 565, 25)
        text(d, x + 366, y + 246, "00 场   ·   " + kind, 20, tint, True)
        text(d, x + 366, y + 301, f"{s['success']} / 20", 37, FG, True)
        text(d, x + 366, y + 348, "完整成功", 18, MUTED)
        for j, outcome in enumerate(records["all"][task]):
            color = GREEN if int(outcome["success"]) else ORANGE if int(outcome["completed"]) else "#41596b"
            a = x + 366 + 11 * j
            d.rounded_rectangle((a, y + 375, a + 8, y + 392), radius=2, fill=color)
    text(d, 48, 1030, "每题展示第 00 场，片段按各自时长变速。色条从左到右为场景 00 至 19。", 22, MUTED)
    for j, (label, color) in enumerate([("成功", GREEN), ("部分完成", ORANGE), ("未完成", "#7893a2")]):
        x = 1372 + j * 176
        d.rounded_rectangle((x, 1021, x + 17, 1038), radius=4, fill=color)
        text(d, x + 27, 1030, label, 21, FG)
    for j, frame_set in enumerate(zip(*clips, strict=True)):
        image = page.copy()
        for i, (body, eye) in enumerate(frame_set):
            x = 44 + (i % 3) * 618
            y = 114 + (i // 3) * 441
            image.paste(body, (x + 14, y + 78))
            image.paste(eye, (x + 358, y + 78))
        ImageDraw.Draw(image).rectangle((44, 1063, 44 + 1832 * (j + 1) / STEPS, 1067), fill=GREEN)
        yield image
    for _ in range(FPS):
        yield image


def frames(root, preview):
    summary = read(root / "pass1/summary.json")
    with (root / "pass1/summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    chosen = {r["task"]: r for r in rows if r["scene"] == "scene_00"}
    if len(rows) != 720 or len(chosen) != 36:
        raise ValueError("incomplete overview")
    chosen["all"] = {t: sorted([r for r in rows if r["task"] == t], key=lambda r: r["scene"]) for t in chosen}
    first = opening(summary)
    if preview:
        first.save(root / "overview_intro.png")
    for _ in range(5 * FPS):
        yield first
    for group in labels.GROUPS:
        print(group, flush=True)
        for i, frame in enumerate(chapter(root, group, chosen, summary)):
            if preview and i == STEPS // 2:
                frame.save(root / f"overview_{group}.jpg", quality=90)
            yield frame
    last = opening(summary, True)
    for _ in range(5 * FPS):
        yield last


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/rua"))
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    path = args.root / "overview.mp4"
    n = write_mp4(path, SIZE, FPS, frames(args.root, args.preview))
    checked = probe(path)
    if n != int(checked["nb_frames"]) or n != 76 * FPS:
        raise ValueError("incomplete montage")
    batch.atomic(
        path.with_suffix(".json"),
        dict(
            scene="scene_00",
            tasks=36,
            fps=FPS,
            frames=n,
            seconds=n / FPS,
            sha256=checksum(path),
            decoded=True,
        ),
    )
    print(path, n, "frames", flush=True)


if __name__ == "__main__":
    main()
