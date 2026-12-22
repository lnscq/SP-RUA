"""Offline review of every handoff. Show only the actual RGB inputs and Qwen's own proposals."""

import argparse
from collections import Counter

from PIL import Image, ImageDraw

from s2b.agent import save
from s2b.onboard.reflect import read
from scripts.render import BACKGROUND, CORAL, PALE, TEAL, WHITE, font, text
from scripts.subgoal_render import STORE, short

REASONS = {
    "no measured slider": "未拟合出可操作的滑轨",
    "unsupported pickup geometry or closed destination": "取放几何或容器检查未通过",
    "current target not visible": "定位模型未返回目标框",
    "planner_chose_hold": "规划器主动暂停",
}
GOLD = "#ffd35a"


def entries(dest):
    rows = []
    for path in sorted(dest.glob("*/*_agent/plan/agent/timeline.json")):
        folder = path.parents[2]
        trace = read(path)
        scan = read(folder / "complete.json")["scan"]
        for i, event in enumerate(trace):
            if not i or trace[i - 1]["executed"] != "rescan":
                continue
            then = trace[i - 1]["detail"]["scan_ticks"][0]
            now = event["tick"]
            capture = path.parent / f"{i:02d}_{now:04d}/camera.png"
            locator = path.parent / f"rescan_{then - scan:04d}/boxes"
            requested = (locator / "request.json").exists()
            record = event["detail"]
            rows.append(
                {
                    "case": str(folder.relative_to(dest)),
                    "now_s": now / 50,
                    "scan_s": then / 50,
                    "before": str((locator / "image.png").relative_to(dest)) if requested else None,
                    "after": str(capture.relative_to(dest)),
                    "query": read(locator / "request.json")["observation"] if requested else {},
                    "boxes": read(locator / "raw.txt") if requested else {},
                    "directive": record.get("directive", ""),
                    "executed": event["executed"],
                    "rejected": record.get("rejected", "planner_chose_hold")
                    if event["executed"] == "hold"
                    else None,
                }
            )
    return rows


def tile(canvas, dest, item, x, y):
    draw = ImageDraw.Draw(canvas)
    reason = item["rejected"]
    label = REASONS.get(reason, reason) if reason else "已接入动作"
    draw.rounded_rectangle((x, y, x + 775, y + 351), radius=14, fill="#192e42")
    text(
        draw,
        x + 18,
        y + 29,
        f"{item['case'].split('/')[-1][:6]}    ·    {item['now_s']:.2f} s",
        22,
        WHITE,
        True,
    )
    text(draw, x + 756, y + 29, label, 20, CORAL if reason else TEAL, True, "rm")
    size = (365, 204)
    if item["before"]:
        with Image.open(dest / item["before"]) as rgb:
            picture = rgb.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        overlay = ImageDraw.Draw(picture)
        for field, color in (("receiver", TEAL), ("target", GOLD)):
            if box := item["boxes"].get(field):
                coords = [round(z * size[i % 2] / 1000) for i, z in enumerate(box)]
                if coords[2] >= coords[0] and coords[3] >= coords[1]:
                    overlay.rectangle(coords, outline=color, width=3)
        canvas.paste(picture, (x + 16, y + 56))
    with Image.open(dest / item["after"]) as image:
        current = image.crop((0, image.height // 2, image.width, image.height))
        canvas.paste(current.resize(size, Image.Resampling.LANCZOS), (x + 394, y + 56))
    text(draw, x + 16, y + 281, f"定位输入   {item['scan_s']:.2f} s", 17, PALE)
    text(draw, x + 394, y + 281, f"规划输入   {item['now_s']:.2f} s", 17, PALE)
    line = item["directive"] or item["executed"]
    points = 18
    while points > 14 and draw.textlength(line, font=font(points)) > 740:
        points -= 1
    while draw.textlength(line, font=font(points)) > 740:
        line = short(line, len(line) - 1)
    text(draw, x + 16, y + 320, line, points, WHITE)


def render(dest):
    rows = entries(dest)
    if not rows:
        raise ValueError("no recorded rescans")
    save(dest / "rescans.json", rows)
    image = Image.new("RGB", (1624, 176 + 373 * ((len(rows) + 1) // 2)), BACKGROUND)
    draw = ImageDraw.Draw(image)
    accepted = sum(r["rejected"] is None for r in rows)
    text(draw, 26, 41, "重新扫描之后，哪一步没有接上？", 33, WHITE, True)
    text(draw, 1596, 41, f"接入后续动作   {accepted} / {len(rows)}", 29, TEAL, True, "rm")
    text(draw, 26, 91, "左图为重扫首帧与模型预测框，右图为决策时的当前帧。两图均来自机载左目。", 22, PALE)
    text(draw, 1305, 91, "■   目标", 21, GOLD, True)
    text(draw, 1444, 91, "■   接收区域", 21, TEAL, True)
    text(
        draw,
        26,
        127,
        "下方保留模型的实际指令。接入动作只表示编译并下发该技能，最终结果由评测器判定。",
        19,
        PALE,
    )
    for i, row in enumerate(rows):
        tile(image, dest, row, 26 + 798 * (i % 2), 159 + 373 * (i // 2))
    image.save(dest / "rescans.jpg", quality=95, subsampling=0)
    print(Counter(row["rejected"] or "started" for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", default="paired")
    dest = (STORE / parser.parse_args().group).resolve()
    if not dest.is_relative_to(STORE.resolve()):
        parser.error("invalid location")
    render(dest)
