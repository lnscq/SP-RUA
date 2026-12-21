"""Create a compact heatmap from all 720 scored rows, with no truncation of failures."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from s2b.onboard.reflect import read
from s2b.rua import labels
from scripts.render import font, text

INK = "#123138"
MUTED = "#536B72"
TEAL = "#007C68"
GOLD = "#F3B544"
MISS = "#DAE4E7"
PAPER = "#F4F8F7"
WHITE = "#FFFFFF"
LEFT = 559
DX = 39


def fit(draw, x, y, value, width, maximum=21, ink=INK):
    size = maximum
    while size > 11 and draw.textlength(value, font=font(size)) > width:
        size -= 1
    text(draw, x, y, value, size, ink)


def matrix(root):
    s = read(root / "summary.json")
    stats = s["whole"]
    with (root / "summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if stats["rescored"] != 720 or len(rows) != 720:
        raise ValueError("incomplete grading")
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    canvas = Image.new("RGB", (1576, 2450), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1576, 176), fill=INK)
    text(
        draw,
        51,
        46,
        "SP-RUA      /      Unitree G1  ·  LinkerHand O6  ·  Qwen3-VL-8B  ·  Sparse5",
        22,
        "#9DDFD1",
        True,
    )
    text(draw, 49, 112, "LocoMan-Base   单次尝试结果", 45, WHITE, True)
    text(draw, 1525, 117, "36 个任务    ×    20 个初始场景", 27, WHITE, True, "rm")

    def ratio(key):
        v = s[key]
        return f"{v['success']} / {v['n']}"

    metrics = [
        ("完整成功   Pass@1", f"{ratio('whole')}   ·   {stats['pass_at_1']:.2%}"),
        ("平均步骤完成比例", f"{stats['mean_progress']:.2%}"),
        ("排除五个开发场景", ratio("excluding_development")),
        ("其余 31 题", ratio("other_tasks")),
    ]
    for i, (name, value) in enumerate(metrics):
        x = 47 + 374 * i
        draw.rounded_rectangle((x, 202, x + 361, 325), radius=15, fill=WHITE)
        text(draw, x + 22, 237, name, 21, MUTED)
        text(draw, x + 22, 286, value, 30, TEAL if not i else INK, True)
    for x, color, label in [(52, TEAL, "完整成功"), (245, GOLD, "部分完成"), (447, MISS, "未完成")]:
        draw.rounded_rectangle((x, 359, x + 26, 385), radius=5, fill=color)
        text(draw, x + 37, 372, label, 21, INK)
    text(draw, 630, 372, "小圆点标记曾练习的初始场景", 20, MUTED)
    text(draw, 1524, 372, "每列表示一个初始场景", 20, MUTED, False, "rm")
    text(draw, 53, 423, "任务", 18, MUTED, True)
    for j in range(20):
        text(draw, LEFT + j * DX + 16, 423, f"{j:02d}", 17, MUTED, False, "mm")
    for x, caption in ((1390, "成功"), (1493, "进度")):
        text(draw, x, 423, caption, 18, MUTED, True, "mm")
    y = 469
    for group, (name, _) in labels.GROUPS.items():
        subset = s["category"][group]
        draw.rounded_rectangle((41, y - 21, 1535, y + 21), radius=7, fill="#E0EEEB")
        text(draw, 53, y, name, 22, INK, True)
        text(draw, 233, y, group, 17, MUTED)
        text(
            draw,
            1521,
            y,
            f"{subset['success']} / 120    ·    {subset['pass_at_1']:.2%}",
            20,
            TEAL,
            True,
            "rm",
        )
        y += 46
        for number in range(1, 7):
            task = f"{group}/task{number}"
            text(draw, 55, y, labels.key(task), 18, MUTED, True)
            fit(draw, 112, y, labels.title(task), 430)
            records = sorted(by_task[task], key=lambda r: r["scene"])
            if len(records) != 20:
                raise ValueError("unequal task coverage")
            for j, r in enumerate(records):
                if r["scene"] != f"scene_{j:02d}":
                    raise ValueError("incorrect scene number")
                fill = TEAL if int(r["success"]) else GOLD if int(r["completed"]) else MISS
                x = LEFT + j * DX
                draw.rounded_rectangle((x, y - 14, x + 32, y + 14), radius=5, fill=fill)
                if int(r["development_overlap"]):
                    draw.ellipse((x + 11, y - 5, x + 21, y + 5), fill=INK, outline=WHITE, width=2)
            k = s["task"][task]
            text(draw, 1390, y, f"{k['success']}/20", 19, INK, True, "mm")
            text(draw, 1493, y, f"{k['mean_progress']:.1%}", 18, MUTED, False, "mm")
            y += 41
        y += 15
    draw.line((48, y - 6, 1525, y - 6), fill="#C7D6D7", width=2)
    text(
        draw,
        51,
        y + 27,
        "进度为各场已完成步骤比例的平均值。部分完成不计入 Pass@1。相同初始场景仅试一次。",
        20,
        INK,
    )
    text(
        draw,
        51,
        y + 62,
        "本地 MuJoCo 3.2.0 适配   ·   每场时限为任务基准的两倍   ·   所有控制先封存再评分   ·   未测 Pass@5 和 Pass@10",
        18,
        MUTED,
    )
    canvas = canvas.crop((0, 0, canvas.width, y + 103))
    canvas.save(root / "matrix.png", optimize=True)
    print(root / "matrix.png", canvas.size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/rua/pass1"))
    matrix(p.parse_args().root)
