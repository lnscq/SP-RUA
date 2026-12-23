"""Compact 36 x 20 success matrix and a local workbook linking to each verified video."""

import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from s2b.onboard.reflect import read
from s2b.rua import labels
from scripts.continuation_rua import RUN
from scripts.continuation_rua_report import is_long
from scripts.render import text
from scripts.rua_matrix import GOLD, INK, MISS, MUTED, PAPER, TEAL, WHITE, fit


def table(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cell(r):
    if r["status"] == "success":
        return TEAL, "✓"
    if is_long(r) and int(r["completed_steps"]) > 0:
        return GOLD, f"{r['completed_steps']}/{r['total_steps']}"
    return MISS, "·"


def group(rows, report):
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    if len(rows) != 720 or len(by_task) != len(report["tasks"]) or len(by_task) != 36:
        raise ValueError("incomplete score matrix")
    for t in report["tasks"]:
        items = by_task[t["task"]]
        items.sort(key=lambda r: r["scene"])
        if [r["scene"] for r in items] != [f"scene_{i:02d}" for i in range(20)]:
            raise ValueError("missing or repeated start")
        if sum(r["status"] == "success" for r in items) != t["successes"]:
            raise ValueError("score matrix disagrees with Pass@1")
    return by_task


def matrix(path, report, by_task):
    canvas = Image.new("RGB", (1660, 2470), PAPER)
    d = ImageDraw.Draw(canvas)
    s, prev, long = (report[k] for k in ("overall", "paired", "long_horizon"))
    d.rectangle((0, 0, 1660, 163), fill=INK)
    text(
        d,
        47,
        42,
        "SP-RUA     /     G1 + 灵心 O6     ·     Sparse5     ·     Qwen3-VL-8B",
        21,
        "#A3DFD2",
        True,
    )
    text(d, 45, 105, "LocoMan-Base   36 题复测", 43, WHITE, True)
    text(
        d, 1610, 106, f"Pass@1    {s['successes']} / 720     {s['success_rate']:.2%}", 38, WHITE, True, "rm"
    )
    items = [
        ("与上轮相比", f"{prev['delta_pp']:+.2f} 个百分点"),
        ("长程整题通过", f"{long['full']}/120    {long['full'] / 120:.2%}"),
        ("长程场均得分", f"{long['mean_completion']:.2%}"),
        ("长程完成步骤", f"{long['earned_steps']}/{long['possible_steps']}    {long['pooled_rate']:.2%}"),
    ]
    for i, (label, value) in enumerate(items):
        x = 44 + 396 * i
        d.rounded_rectangle((x, 185, x + 380, 300), 10, fill=WHITE)
        text(d, x + 21, 214, label, 20, MUTED)
        text(d, x + 21, 260, value, 29, TEAL, True)
    for x, color, label in ((48, TEAL, "整题通过"), (235, GOLD, "长程部分得分"), (488, MISS, "其余未过")):
        d.rounded_rectangle((x, 326, x + 25, 350), 4, fill=color)
        text(d, x + 35, 338, label, 20, INK)
    text(d, 1610, 338, "每列为一个官方起点，同一起点只执行一次", 20, MUTED, False, "rm")
    text(d, 52, 388, "任务", 18, MUTED, True)
    for i in range(20):
        text(d, 580 + i * 42, 388, f"{i:02d}", 18, MUTED, False, "mm")
    for x, title in [(1455, "通过场次"), (1560, "较上轮")]:
        text(d, x, 388, title, 18, MUTED, True, "mm")
    y = 435
    for c in report["categories"]:
        d.rounded_rectangle((43, y - 20, 1616, y + 21), 6, fill="#DEEDEB")
        text(d, 54, y, c["name"], 23, INK, True)
        text(d, 252, y, c["category"], 17, MUTED)
        text(d, 1606, y, f"{c['successes']} / 120    ·    {c['success_rate']:.2%}", 21, TEAL, True, "rm")
        y += 46
        for t in report["tasks"]:
            if not t["task"].startswith(c["category"] + "/"):
                continue
            text(d, 54, y, labels.key(t["task"]), 18, MUTED, True)
            fit(d, 111, y, t["name"], 425)
            for i, row in enumerate(by_task[t["task"]]):
                x = 580 + i * 42
                color, mark = cell(row)
                d.rounded_rectangle((x - 18, y - 14, x + 18, y + 14), 5, fill=color)
                if color == GOLD:
                    text(d, x, y, mark, 15, INK, True, "mm")
                elif color == TEAL:
                    d.line([(x - 6, y), (x - 1, y + 5), (x + 7, y - 5)], fill=WHITE, width=3)
            text(d, 1455, y, f"{t['successes']}/20", 19, INK, True, "mm")
            delta = t["gained"] - t["lost"]
            text(
                d,
                1560,
                y,
                f"{delta:+d}" if delta else "0",
                19,
                TEAL if delta > 0 else "#A63F2D" if delta < 0 else MUTED,
                True,
                "mm",
            )
            y += 41
        y += 13
    d.line((46, y - 6, 1616, y - 6), fill=MISS, width=2)
    text(
        d,
        47,
        y + 25,
        "长程任务按官方顺序子目标计分，部分得分不计入整题通过。场均得分按场等权，完成步骤按步等权。",
        20,
        INK,
    )
    text(
        d,
        47,
        y + 60,
        "本地改装本体复测   ·   保留 5 个早期开发起点   ·   较上轮为同起点通过场次净变化   ·   仅评测 Pass@1",
        18,
        MUTED,
    )
    canvas.crop((0, 0, canvas.width, y + 99)).save(path)


def workbook(path, report, by_task, rows, steps):
    import xlsxwriter

    with xlsxwriter.Workbook(path, {"strings_to_formulas": False, "strings_to_urls": False}) as wb:

        def fmt(bg=WHITE, fg=INK, **kw):
            return wb.add_format(
                {
                    "font_name": "Microsoft YaHei",
                    "font_size": 10,
                    "align": "center",
                    "valign": "vcenter",
                    "bg_color": bg,
                    "font_color": fg,
                    **kw,
                }
            )

        title = fmt(INK, WHITE, bold=True, font_size=15, align="left", indent=1)
        note = fmt(PAPER, MUTED, align="left", indent=1)
        header = fmt("#D9EBE8", INK, bold=True)
        link = fmt(WHITE, TEAL, underline=True)
        percent = fmt(num_format="0.00%")
        decimal = fmt(num_format="0.00")
        plain, left = fmt(), fmt(align="left", indent=1)
        cells = {
            c: fmt(c, WHITE if c == TEAL else INK, bold=True, border=1, border_color=WHITE)
            for c in (TEAL, GOLD, MISS)
        }

        def sheet(name, line, detail, headers, widths, freeze):
            sh = wb.add_worksheet(name)
            sh.hide_gridlines(2)
            sh.set_landscape()
            sh.fit_to_pages(1, 0)
            sh.repeat_rows(0, 2)
            sh.set_zoom(85)
            sh.set_default_row(21)
            sh.set_row(0, 34)
            sh.set_row(1, 26)
            sh.set_row(2, 24)
            sh.merge_range(0, 0, 0, len(headers) - 1, line, title)
            sh.merge_range(1, 0, 1, len(headers) - 1, detail, note)
            sh.write_row(2, 0, headers, header)
            for i, w in enumerate(widths):
                sh.set_column(i, i, w)
            sh.freeze_panes(3, freeze)
            return sh

        s, lh = report["overall"], report["long_horizon"]
        sh = sheet(
            "36 题总览",
            f"LocoMan-Base    ·    G1 + O6    ·    Pass@1    {s['successes']}/720    {s['success_rate']:.2%}",
            "绿色为通过，黄色为长程部分得分，灰色为其余未过。点击格子可打开对应录像，需保留同目录的 episodes 文件夹。每个起点一次。",
            ["类别", "编号", "任务", "成功场次", "本轮", "上轮", "净变化"]
            + [f"{j:02d}" for j in range(20)],
            [16, 8, 48, 12, 11, 11, 10] + [5] * 20,
            3,
        )
        for i, t in enumerate(report["tasks"], 3):
            sh.write(i, 0, labels.category(t["task"]), header)
            sh.write(i, 1, labels.key(t["task"]), plain)
            sh.write(i, 2, t["name"], left)
            sh.write(i, 3, t["successes"], plain)
            sh.write(i, 4, t["success_rate"], percent)
            sh.write(i, 5, t["prior_rate"], percent)
            sh.write(i, 6, t["gained"] - t["lost"], plain)
            for j, r in enumerate(by_task[t["task"]], 7):
                color, mark = cell(r)
                sh.write_url(i, j, "external:" + r["video"], cells[color], mark)
        sh.fit_to_pages(1, 1)
        sh = sheet(
            "类别对照",
            "同一组官方起点    ·    本轮与上一轮整题成功率",
            "每类 120 场。新增和失去分别统计同一起点由未过转为通过、由通过转为未过的场次。差值单位为百分点。",
            [
                "类别",
                "场次",
                "通过",
                "本轮成功率",
                "上轮通过",
                "上轮成功率",
                "差值",
                "新增",
                "失去",
                "都通过",
                "都未过",
            ],
            [20, 11, 11, 17, 13, 17, 13, 11, 11, 12, 12],
            1,
        )
        total = {**s, **report["paired"], "name": "合计"}
        for i, c in enumerate([*report["categories"], total], 3):
            sh.write_row(
                i,
                0,
                [
                    c["name"],
                    c["valid_trials"],
                    c["successes"],
                    c["success_rate"],
                    c["prior_successes"],
                    c["prior_rate"],
                    c["delta_pp"],
                    c["gained"],
                    c["lost"],
                    c["both_success"],
                    c["both_failed"],
                ],
                header if i == 9 else plain,
            )
            sh.write(i, 3, c["success_rate"], percent)
            sh.write(i, 5, c["prior_rate"], percent)
            sh.write(i, 6, c["delta_pp"], decimal)
        sh = sheet(
            "长程分步",
            f"长程    ·    全过 {lh['full']}/120    ·    部分完成 {lh['partial']} 场    ·    场均得分 {lh['mean_completion']:.2%}",
            "前置满足是已完成之前所有步骤的场次。止于此步是本步为第一个未完成目标的场次。达成时间从本场开始计。",
            [
                "编号",
                "任务",
                "场均得分",
                "全过",
                "步骤",
                "官方子目标",
                "前置满足",
                "达成",
                "止于此步",
                "达成时间中位数（秒）",
            ],
            [8, 46, 14, 10, 10, 36, 14, 12, 14, 26],
            2,
        )
        i = 3
        for t in report["long_tasks"]:
            for g in t["goals"]:
                sh.write_row(
                    i,
                    0,
                    [
                        labels.key(t["task"]),
                        t["name"],
                        t["mean_completion"],
                        t["full"],
                        g["step"],
                        g["name"],
                        g["reached"],
                        g["completed"],
                        g["stopped_here"],
                        g["median_elapsed_s"],
                    ],
                    plain,
                )
                sh.write(i, 2, t["mean_completion"], percent)
                sh.write(i, 9, g["median_elapsed_s"], decimal)
                i += 1
        sh.autofilter(2, 0, i - 1, 9)
        sh = sheet(
            "逐场记录",
            "720 场原始结果    ·    单次尝试",
            "主表只看整题成功。每行可以直接查看回放和原始判分文件。",
            [
                "编号",
                "任务",
                "起点",
                "本轮",
                "上轮",
                "判停原因",
                "用时（秒）",
                "Qwen 请求",
                "早期开发重合",
                "视频",
                "判题记录",
            ],
            [8, 46, 15, 11, 11, 33, 15, 15, 18, 12, 14],
            3,
        )
        for i, r in enumerate(rows, 3):
            sh.write_row(
                i,
                0,
                [
                    labels.key(r["task"]),
                    r["name"],
                    r["scene"],
                    r["status"],
                    r["prior_status"],
                    r["reason"],
                    float(r["seconds"]),
                    int(r["qwen_queries"]),
                    "是" if r["historical_development_overlap"] == "True" else "否",
                ],
                plain,
            )
            sh.write_url(i, 9, "external:" + r["video"], link, "回放")
            sh.write_url(i, 10, "external:" + r["result"], link, "原始判分")
        sh.autofilter(2, 0, len(rows) + 2, 10)
        sh = sheet(
            "长程逐步记录",
            "120 场    ·    280 个官方判定步骤",
            "达成时间空白表示该步未达成。分数按整场记录，每个场景只计一次。",
            [
                "编号",
                "起点",
                "步骤",
                "官方子目标",
                "已完成",
                "达成时间（秒）",
                "本场得分",
                "整题结果",
                "录像",
            ],
            [11, 17, 11, 38, 13, 20, 16, 15, 14],
            2,
        )
        for i, r in enumerate(steps, 3):
            sh.write_row(
                i,
                0,
                [
                    labels.key(r["task"]),
                    r["scene"],
                    int(r["step"]),
                    r["name"],
                    "是" if r["completed"] == "True" else "否",
                    float(r["elapsed"]) if r["elapsed"] else None,
                    r["trial_points"],
                    r["status"],
                ],
                plain,
            )
            sh.write_url(i, 8, "external:" + r["video"], link, "回放")
        sh.autofilter(2, 0, len(steps) + 2, 8)


def main(root: Path = RUN):
    report = read(root / "report.json")
    rows, steps = table(root, "scenes.csv"), table(root, "subgoals.csv")
    by_task = group(rows, report)
    if len(steps) != 280 or not all((root / r["video"]).is_file() for r in rows):
        raise ValueError("incomplete evidence")
    matrix(root / "matrix.png", report, by_task)
    workbook(root / "results.xlsx", report, by_task, rows, steps)


if __name__ == "__main__":
    main()
