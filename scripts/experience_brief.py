"""Produce a four-page local paper summary and show every trial, in official scene order."""

import argparse
import io
from pathlib import Path

import pymupdf as pdf
from fontTools import subset
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua import labels
from scripts.experience_rua import RUN, UPSTREAM, batch
from scripts.experience_rua_report import breakdown, require_valid
from scripts.experience_upstream import load

W, H = 595, 842
NIGHT = "#122B3B"
SLATE = "#476473"
GREEN = "#007864"
SOFT = "#E8F4F1"
GRAY = "#CCDBDF"
LIGHT = "#F4F7F8"
PAPER = "#FFFFFF"
FONTS = Path("/usr/share/fonts/opentype/noto")


def color(h):
    return tuple(c / 255 for c in bytes.fromhex(h.lstrip("#")))


def subset_font(weight, letters):
    src = FONTS / f"NotoSansCJK-{weight}.ttc"
    font = TTFont(src, fontNumber=2)
    opt = subset.Options()
    opt.layout_features = []
    opt.hinting = False
    sub = subset.Subsetter(options=opt)
    sub.populate(text="".join(sorted(letters)))
    sub.subset(font)
    # MuPDF writes glyph IDs for text. Convert the small CFF subset to TrueType
    # so that the original Adobe CID mapping cannot remap glyphs at display time.
    order = font.getGlyphOrder()
    glyphs = font.getGlyphSet()
    built = FontBuilder(font["head"].unitsPerEm, isTTF=True)
    built.setupGlyphOrder(order)
    built.setupCharacterMap(font.getBestCmap())
    outlines = {}
    for key in order:
        pen = TTGlyphPen(None)
        curves = Cu2QuPen(pen, max_err=0.45, reverse_direction=True)
        glyphs[key].draw(curves)
        outlines[key] = pen.glyph()
    built.setupGlyf(outlines)
    built.setupHorizontalMetrics({k: font["hmtx"].metrics[k] for k in order})
    h = font["hhea"]
    built.setupHorizontalHeader(ascent=h.ascent, descent=h.descent)
    built.setupNameTable(
        {
            "familyName": "Noto Sans CJK SC",
            "styleName": weight,
            "fullName": "Noto Sans CJK SC " + weight,
            "psName": "NotoSansCJKsc-" + weight,
            "copyright": font["name"].getDebugName(0) or "Noto Sans CJK SC",
        }
    )
    built.setupOS2(
        sTypoAscender=h.ascent,
        sTypoDescender=h.descent,
        usWinAscent=h.ascent,
        usWinDescent=-h.descent,
        usWeightClass=700 if weight == "Bold" else 400,
    )
    built.setupPost()
    data = io.BytesIO()
    built.save(data)
    return pdf.Font(fontbuffer=data.getvalue())


class Page:
    def __init__(self, doc, i, caption, label):
        self.p = doc.new_page(width=W, height=H)
        self.texts = []
        self.rect(38, 33, 44, 39, GREEN)
        self.line(52, 39, "SP-RUA     /     LOCOMAN-BASE", 8.1, GREEN, True)
        self.line(557, 39, caption, 8.1, SLATE, True, right=True)
        self.rect(38, 52, 557, 52.7, GRAY)
        self.rect(38, 793, 557, 793.6, GRAY)
        self.line(38, 812, "G1 + LinkerHand O6      /      Sparse5      /      Qwen3-VL-8B", 8.2, SLATE)
        self.line(557, 812, f"{label}     ·     0{i} / 04", 8.2, SLATE, True, right=True)

    def rect(self, x, y, xx, yy, fill):
        self.p.draw_rect(pdf.Rect(x, y, xx, yy), color=None, fill=color(fill))

    def line(self, x, y, text, size=11, fill=NIGHT, bold=False, *, right=False, width=None):
        self.texts.append((x, y, text, size, fill, bold, right, width))

    def paragraph(self, x, y, lines, size=11, spacing=19, width=514, fill=NIGHT):
        for j, line in enumerate(lines):
            self.line(x, y + spacing * j, line, size, fill, width=width)

    def cells(self, y, rows):
        for i, r in enumerate(rows):
            x = 322 + 8 * i + (i // 5) * 3
            if r["status"] == "success":
                self.rect(x, y - 7, x + 5.8, y, GREEN)
            elif r["status"] == "fail":
                self.rect(x, y - 7, x + 5.8, y, "#99AEB7")
                self.rect(x + 0.85, y - 6.15, x + 4.95, y - 0.85, PAPER)
            else:
                raise ValueError("unexpected episode status")

    def render(self, fonts):
        for x, y, txt, sz, c, b, right, limit in self.texts:
            face = fonts[int(b)]
            if any(ord(ch) > 32 and not face.has_glyph(ord(ch)) for ch in txt):
                raise ValueError(f"missing glyph in {txt}")
            extent = face.text_length(txt, fontsize=sz)
            if limit and extent > limit:
                sz = sz * limit / extent
                extent = limit
            if sz < 7.7:
                raise ValueError(f"unreadable text {txt}")
            left = x - extent if right else x
            if left < 30 or left + extent > 564:
                raise ValueError(f"page overflow {txt}")
            writer = pdf.TextWriter(self.p.rect)
            writer.append((left, y), txt, font=face, fontsize=sz)
            writer.write_text(self.p, color=color(c))


def opening(doc, result, groups, root):
    p = Page(doc, 1, "研究记录    /    2026.12.22", "评测结果")
    p.line(38, 99, "机载交互经验与全身移动操作", 25, NIGHT, True)
    p.line(38, 126, "在 LocoMan-Base 的 36 项任务上测试冻结的 G1 与灵心 O6 控制策略", 11.2, SLATE)
    p.rect(38, 152, 557, 258, NIGHT)
    p.line(54, 179, "整题成功率     /     Pass@1", 10.5, "#95E2CD", True)
    p.line(52, 233, f"{result['success_rate']:.2%}", 38, PAPER, True)
    p.line(245, 188, f"{result['successes']} 场成功    /    {result['failures']} 场未完成", 16, PAPER, True)
    p.line(245, 215, f"{result['valid_trials']} 个有效初态，每个初态只尝试一次。", 10.5, PAPER)
    p.line(
        245,
        235,
        f"成功场次平均 {result['mean_success_steps']:.2f} 个控制周期，基础设施错误为 0。",
        10.5,
        PAPER,
        width=295,
    )
    p.line(38, 294, "各类任务的整题通过情况", 14, NIGHT, True)
    p.line(557, 294, "每类 6 题，每题 20 场", 9, SLATE, right=True)
    for j, row in enumerate(groups):
        y = 329 + 31 * j
        p.line(38, y, row["name"], 11.3, NIGHT, True)
        p.rect(146, y - 8.8, 390, y - 1.6, LIGHT)
        p.rect(146, y - 8.8, 146 + 244 * row["success_rate"], y - 1.6, GREEN)
        p.line(476, y, f"{row['successes']} / 120", 10, SLATE, right=True)
        p.line(557, y, f"{row['success_rate']:.2%}", 11.3, NIGHT, True, right=True)
    p.rect(38, 508, 557, 509, GRAY)
    p.line(38, 542, "结果如何解读", 14, NIGHT, True)
    p.paragraph(
        38,
        570,
        [
            "单手侧抓后放入桌面盒子的任务 20 场全部通过。换到有高度差的货架，罐子放到下层通过",
            "17 场，向上层放置未通过。现有证据不足以推断同一抓法可以稳定适配不同的落放几何。",
            "长序列的 20 场成功全部来自拉开抽屉后把罐子送入的任务。其余五题均未完整通过。",
        ],
    )
    p.rect(38, 644, 557, 777, SOFT)
    p.line(53, 668, "适用范围", 11.7, GREEN, True)
    p.paragraph(
        53,
        690,
        [
            "本地部署替换了原机器人配置、站姿和 SONIC 控制器。任务判停与汇总使用 LocoMan 上游代码。",
            "使用 216 条官方人类示范并保留同指令检索。旧版已测试相同基准，早期开发用过其中五个初态。",
            "本轮没有剔除这些初态，也未混入旧工程轮的任何场次。只测 Pass@1，未测 Pass@5 或 Pass@10。",
            "结果仅对应当前本地改装系统，未提交官方榜单。",
        ],
        10.2,
        18,
        486,
    )
    return p


def method(doc, root):
    p = Page(doc, 2, "METHOD    /    AUDIT", "方法与核验")
    p.line(38, 96, "从重复执行中提取可复用经验", 22, NIGHT, True)
    p.line(
        38, 121, "在经验学习阶段固定视觉语言模型和跟踪器，只更新运动参考、共享参数及执行条件。", 10.8, SLATE
    )
    blocks = [
        (
            "示范初始化与运动重定向",
            [
                "每题使用 6 条训练示范。读取时间、机器人根位姿、43 个关节量与头部左目图像，去掉初始",
                "平移和偏航，再将手部运动映射到两只 O6。官方示范中的物体状态列不进入动作学习。",
            ],
        ),
        (
            "闭环执行与轨迹修正",
            [
                "每条示范执行 5 轮跟踪修正。依据关节编码器、陀螺仪和足底运动学估计本体位姿，平滑并",
                "限制残差后更新参考。保留轨迹的掌心误差中位数从 7.78 厘米降至 2.80 厘米。该量只描述",
                "训练参考的跟踪精度，无法证明物体随手运动。",
            ],
        ),
        (
            "共享接触参数与失败处理",
            [
                "Codex 根据训练交互归纳触发条件、修正动作、复核信号与退出条件。程序在多个起点上筛选",
                "参数。20 个困难起点上的 85 次复看均未恢复稳定持物证据，因此关闭重复抓取。平面单手",
                "试提判空时撤手等待。双手经验侧重夹持间距与高差，长序列复用分段示范。",
            ],
        ),
        (
            "冻结部署与测试",
            [
                "Qwen3-VL-8B 从统一提示、指令及左目 RGB 提取接触类别和目标框。程序按局部几何生成",
                "动作或检索同指令轨迹。Sparse5 驱动全身，两只 O6 各接收 6 路连续指令。策略不读取评测",
                "场景编号、物体真值、碰撞箱、外部视角或判据反馈。评测期间无人工干预。",
            ],
        ),
        (
            "计时、判停与汇总",
            [
                "物理积分频率 2 kHz，控制频率 50 Hz。0.4 秒预热后开始计时。侧倾与所有子任务共享每题",
                "基准值两倍的仿真时限，模型推理暂停物理。上游 run_loop 逐步调用原判据，保留各题的",
                "持续成功和跌倒要求。全部 720 场结束后调用上游 metrics.build_summary 汇总。",
            ],
        ),
    ]
    y = 165
    for i, (title, rows) in enumerate(blocks):
        p.line(38, y, f"0{i + 1}", 11.5, GREEN, True)
        p.line(71, y, title, 12.6, NIGHT, True)
        p.paragraph(71, y + 23, rows, 10.5, 17.2, 480)
        y += 98 if i == 0 else 106
    audit = read(root / "audit.json")
    replay = read(root / "replay_check.json")
    world = read(root / "world_check.json")
    if not (
        audit["exact"]
        and replay["all_matched"]
        and world["all_matched"]
        and all(r["episodes"] == 720 for r in (audit, replay, world))
    ):
        raise ValueError("incomplete integrity records")
    p.rect(38, 682, 557, 778, SOFT)
    p.line(53, 705, "独立复核", 11.7, GREEN, True)
    p.paragraph(
        53,
        728,
        [
            f"使用机载记录与缓存的 8B 回复复算 {audit['ticks']:,} 个周期，动作指令逐项一致。以归档状态回放上游",
            "判据，所有场次的成败与判停时刻一致。旧工程轮因 94 场日志中断，整轮从本次统计中排除。",
        ],
        10.1,
        17,
        488,
    )
    version = UPSTREAM["revision"]
    p.line(
        53,
        764,
        f"LocoMan   {version[:12]}       /       SP-RUA   {read(root / 'manifest.json')['code'][:12]}       /       点击查看上游规则",
        8.4,
        GREEN,
        True,
    )
    p.p.insert_link(
        dict(
            kind=pdf.LINK_URI,
            uri=f"https://github.com/LocoManBench/LocoMan/blob/{version}/README.zh-CN.md#rua-评测规则",
            **{"from": pdf.Rect(48, 750, 548, 772)},
        )
    )
    return p


def matrix(doc, page, groups, tasks, episodes):
    p = Page(doc, page, "PASS@1    /    逐场记录", "任务与场景")
    p.line(38, 93, "逐题结果与全部初态", 21, NIGHT, True)
    p.line(38, 118, "每行 20 格，按官方初始场景从 00 到 19 排列。", 10.4, SLATE)
    p.rect(370, 110, 377, 118, GREEN)
    p.line(383, 118, "成功", 9.6, SLATE)
    p.rect(438, 110, 445, 118, "#99AEB7")
    p.rect(439, 111, 444, 117, PAPER)
    p.line(451, 118, "未完成", 9.6, SLATE)
    p.line(557, 118, "成功 / 场次", 9.6, SLATE, right=True)
    for i, cat in enumerate(groups):
        y = 138 + 215 * i
        p.rect(38, y, 557, y + 28, SOFT)
        p.line(46, y + 19, cat["name"], 11.5, GREEN, True)
        p.line(125, y + 18, cat["category"], 8.8, SLATE)
        p.line(
            548,
            y + 19,
            f"{cat['successes']} / 120      {cat['success_rate']:.2%}",
            10.5,
            GREEN,
            True,
            right=True,
        )
        for ix in range(6):
            key = cat["category"] + f"/task{ix + 1}"
            row = tasks[key]
            entries = sorted([r for r in episodes if r["task"] == key], key=lambda r: r["scene"])
            if len(entries) != 20:
                raise ValueError("invalid scene count")
            t = y + 48 + 28 * ix
            p.line(44, t, labels.key(key), 9.6, SLATE, True)
            p.line(70, t, row["name"], 10.4, NIGHT, width=244)
            p.cells(t, entries)
            p.line(548, t, f"{row['successes']} / 20", 10.3, NIGHT, True, right=True)
            if ix < 5:
                p.rect(38, t + 9, 557, t + 9.4, GRAY)
    return p


def export(root, path):
    batch.sealed(root)
    _, metrics, _ = load()
    result = read(root / "summary.json")
    require_valid(result, 720)
    if metrics.build_summary(result["episodes"], 720) != result:
        raise ValueError("summary changed")
    rows, groups = breakdown(result["episodes"], root)
    tasks = {r["task"]: r for r in rows}
    # Prevent the textual discussion from carrying over to a different release.
    if checksum(root / "summary.json") != "5037b1df426ee201f51668951e6c20e1327a22c3276cd3a41497de5695be45a5":
        raise ValueError("release-specific discussion requires this exact run")
    doc = pdf.open()
    doc.set_metadata(
        dict(title="SP-RUA 机载交互经验与全身移动操作", subject="LocoMan-Base / Local G1 + O6 / Pass@1")
    )
    pages = [
        opening(doc, result, groups, root),
        method(doc, root),
        matrix(doc, 3, groups[:3], tasks, result["episodes"]),
        matrix(doc, 4, groups[3:], tasks, result["episodes"]),
    ]
    fonts = [
        subset_font(weight, {ch for page in pages for row in page.texts if row[5] == b for ch in row[2]})
        for b, weight in enumerate(("Regular", "Bold"))
    ]
    for i, page in enumerate(pages):
        page.p = doc[i]
        page.render(fonts)
    doc.set_toc(
        [
            [1, title, i + 1]
            for i, title in enumerate(
                ["整题成功率", "经验与核验", "上肢、下肢与长序列", "双手、全身与姿态适应"]
            )
        ]
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    doc.save(path, deflate=True, garbage=4)
    doc.close()
    with pdf.open(path) as check:
        if len(check) != 4 or "52.92%" not in check[0].get_text():
            raise ValueError("bad page output")
        print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RUN.parent / "SP-RUA-G1-O6.pdf")
    export(RUN, p.parse_args().out)
