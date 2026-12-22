"""A fixed scene_00 overview with all 20 outcomes for every LocoMan-Base task."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua import labels
from scripts.experience_rua import BASE, batch
from scripts.experience_rua_report import breakdown, require_valid, videos
from scripts.render import text
from scripts.render_lift import BG, FG, GREEN, MUTED, ORANGE, PANEL
from scripts.render_onboard import write_mp4
from scripts.rua_overview import FPS, SIZE, STEPS, src_frames, words
from scripts.verify_videos import probe

RULE = "#334e60"


def title_card(result, groups, ending):
    page = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(page)
    text(d, 94, 90, "LOCOMAN-BASE      /      RUA      /      PASS@1", 27, GREEN, True)
    text(
        d,
        1826,
        90,
        "Unitree G1     +     LinkerHand O6     /     Sparse5     /     Qwen3-VL-8B",
        25,
        MUTED,
        False,
        "rm",
    )
    d.line((94, 144, 1826, 144), fill=RULE, width=2)
    text(d, 90, 272, "36 项任务的本地测试" if not ending else "完整任务成功率", 62, FG, True)
    text(d, 1825, 263, f"{result['success_rate']:.2%}", 92, GREEN, True, "rm")
    text(
        d,
        95,
        376,
        f"每项 20 个官方初态，每个初态尝试一次。共完成 {result['successes']} / 720 场，未完成 {result['failures']} 场。",
        34,
        FG,
        True,
    )
    for j, r in enumerate(groups):
        left = 94 + (j % 2) * 882
        y = 515 + (j // 2) * 135
        d.rounded_rectangle((left, y - 50, left + 850, y + 57), radius=16, fill=PANEL)
        text(d, left + 33, y, r["name"], 31, FG, True)
        text(d, left + 809, y, f"{r['successes']} / 120      {r['success_rate']:.2%}", 31, FG, True, "rm")
        d.rectangle((left + 18, y + 50, left + 832, y + 54), fill=RULE)
        if r["successes"]:
            d.rectangle((left + 18, y + 50, left + 18 + 814 * r["success_rate"], y + 54), fill=GREEN)
    msg = (
        "以官方示范学习。使用本地 G1＋O6 控制器和上游同步判据，未提交官方榜单。"
        if ending
        else "每项固定播放第 00 场，按各自时长压缩到 10 秒。结果栏包含全部 20 场。"
    )
    text(d, 95, 949, msg, 32, MUTED, True)
    return page


def group_pages(root, cat, tasks, rows):
    page = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(page)
    group = cat["category"]
    text(d, 46, 57, f"{list(labels.GROUPS).index(group) + 1:02d}     /     {cat['name']}", 40, FG, True)
    text(d, 490, 60, group, 24, MUTED)
    text(
        d, 1873, 57, f"{cat['successes']} / 120 场     ·     {cat['success_rate']:.2%}", 34, GREEN, True, "rm"
    )
    clips = []
    for i in range(6):
        key = f"{group}/task{i + 1}"
        entries = rows[key]
        task = tasks[key]
        sample = entries[0]
        if [r["scene"] for r in entries] != [f"scene_{j:02d}" for j in range(20)]:
            raise ValueError(key)
        clips.append(src_frames(root / "videos" / labels.video_name(sample)))
        x = 44 + (i % 3) * 618
        y = 114 + (i // 3) * 441
        d.rounded_rectangle((x, y, x + 598, y + 421), radius=17, fill=PANEL)
        words(d, x + 16, y + 39, labels.key(key) + "   " + task["name"], 565, 25)
        success = sample["status"] == "success"
        text(
            d,
            x + 366,
            y + 246,
            "00 场   ·   " + ("成功" if success else "未完成"),
            20,
            GREEN if success else ORANGE,
            True,
        )
        text(d, x + 366, y + 301, f"{task['successes']} / 20", 37, FG, True)
        text(d, x + 366, y + 348, "整题成功", 18, MUTED)
        for j, item in enumerate(entries):
            a = x + 366 + 11 * j
            color = GREEN if item["status"] == "success" else ORANGE
            d.rounded_rectangle((a, y + 375, a + 8, y + 392), radius=2, fill=color)
    text(d, 48, 1030, "固定播放第 00 场，两路画面均为回放。色条从左至右为场景 00 至 19。", 23, MUTED)
    for j, (label, color) in enumerate([("成功", GREEN), ("未完成", ORANGE)]):
        x = 1500 + j * 174
        d.rounded_rectangle((x, 1021, x + 17, 1038), radius=4, fill=color)
        text(d, x + 29, 1030, label, 21, FG)
    for j, frames in enumerate(zip(*clips, strict=True)):
        image = page.copy()
        for i, (body, eye) in enumerate(frames):
            x = 44 + (i % 3) * 618
            y = 114 + (i // 3) * 441
            image.paste(body, (x + 14, y + 78))
            image.paste(eye, (x + 358, y + 78))
        ImageDraw.Draw(image).rectangle((44, 1062, 44 + 1832 * (j + 1) / STEPS, 1067), fill=GREEN)
        yield image
    for _ in range(FPS):
        yield image


def frames(root, result):
    target = root / "pass1"
    tasks, groups = breakdown(result["episodes"], target)
    tasks = {r["task"]: r for r in tasks}
    rows = {
        t: sorted((r for r in result["episodes"] if r["task"] == t), key=lambda r: r["scene"]) for t in tasks
    }
    page = title_card(result, groups, False)
    page.save(root / "overview.png")
    for _ in range(5 * FPS):
        yield page
    for cat in groups:
        print(cat["category"], flush=True)
        for j, frame in enumerate(group_pages(root, cat, tasks, rows)):
            if j == STEPS // 2:
                frame.save(root / f"overview_{cat['category']}.jpg", quality=92)
            yield frame
    page = title_card(result, groups, True)
    for _ in range(5 * FPS):
        yield page


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    root = p.parse_args().root.resolve()
    target = root / "pass1"
    batch.sealed(target)
    result = read(target / "summary.json")
    require_valid(result, 720)
    table = videos(target, read(target / "schedule.json"))
    out = root / "overview.mp4"
    n = write_mp4(out, SIZE, FPS, frames(root, result))
    check = probe(out)
    if (
        int(check["nb_frames"]) != n
        or n != 76 * FPS
        or check["codec_name"] != "h264"
        or (check["width"], check["height"]) != SIZE
    ):
        raise ValueError("incomplete reel")
    batch.atomic(
        out.with_suffix(".json"),
        dict(
            sha256=checksum(out),
            frames=n,
            fps=FPS,
            seconds=n / FPS,
            source_summary=checksum(target / "summary.json"),
            decoded=True,
            fixed_examples={k: v["sha256"] for k, v in table.items() if k.endswith("/scene_00.mp4")},
        ),
    )
    print(out, n, n / FPS, flush=True)


if __name__ == "__main__":
    main()
