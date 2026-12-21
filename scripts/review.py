"""Build standalone, offline experiment browsers. Media paths are relative to each HTML file."""

import argparse
import csv
import json
from pathlib import Path

from s2b.locoman.scene import CHINESE
from s2b.onboard.reflect import read
from s2b.rua import labels
from scripts.render_rua import ATTEMPTS


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(root, items, settings):
    for item in items:
        if not (root / item["video"]).is_file():
            raise FileNotFoundError(item["video"])
    if len({r["video"] for r in items}) != len(items):
        raise ValueError("duplicate video")
    data = json.dumps(dict(items=items, **settings), ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("review.html").read_text()
    dest = root / "index.html"
    dest.write_text(template.replace("__REVIEW_DATA__", data))
    print(dest, len(items), "entries")


def ratio(k):
    return f"{k['success']}/{k['n']}"


def onboard(root):
    views = {"home": "原站位", "left": "左移并左转", "right": "右移并右转", "back": "后移", "front": "前移"}
    variants = {"first": "初次", "round1": "首轮", "frozen": "冻结"}
    for which, obj in [("target", "目标"), ("source", "对象")]:
        for key, word in [("left", "左移"), ("right", "右移"), ("forward", "前移"), ("back", "后移")]:
            views[which + "_" + key] = obj + word
    entries = {}
    for prefix in ["", "objects/"]:
        for r in records(root / prefix / "evaluation/matrix.csv"):
            title = CHINESE[r["task"]]
            label = views[r["view"]]
            test = (
                "移动操作对象"
                if r["view"].startswith("source_")
                else "移动目标"
                if r["view"].startswith("target_")
                else "改变站位"
                if r["view"] != "home"
                else "原站位"
            )
            tag = variants[r["variant"]]
            file = prefix + "videos/formal/" + r["view"] + "/" + r["task"] + "/" + r["variant"] + ".mp4"
            info = read((root / prefix / "evaluation" / r["view"] / r["task"] / r["variant"]) / "result.json")
            entries[file] = dict(
                video=file,
                group=test,
                title=title + " · " + label,
                subtitle=tag + "技能  /  " + r["task"],
                phase=tag,
                kind="对照",
                key=tag + "版本",
                dev=False,
                tag="完成" if int(r["success"]) else "部分完成" if int(r["completed"]) else "未完成",
                detail=f"达成 {r['completed']}/{r['steps']} 步　·　{float(r['elapsed']):.2f} s　·　{info['reason']}",
            )
    for r in records(root / "videos/index.csv"):
        if r["mode"] == "formal":
            continue
        group = "电机诊断" if r["mode"] == "diagnostic" else "相对技能练习"
        file = "videos/" + r["file"]
        entries[file] = dict(
            video=file,
            group=group,
            title=Path(r["file"]).parent.name + " / " + Path(r["file"]).stem,
            subtitle=r["file"],
            phase=r["file"].split("/")[1],
            kind="练习",
            key=r["file"],
            tag="未评分",
            detail=f"机载回放　·　{r['duration_s']} s",
            dev=False,
        )
    a = read(root / "evaluation/summary.json")
    b = read(root / "objects/evaluation/summary.json")

    def pair(x):
        return ratio(x["first"]) + " → " + ratio(x["frozen"])

    cards = [
        ["原站位", pair(a["nominal"])],
        ["改变站位", pair(a["shifted"])],
        ["移动操作对象", pair(b["source"])],
        ["移动目标", pair(b["target"])],
    ]
    write(
        root,
        list(entries.values()),
        dict(
            header="五项技能迁移对照",
            label="SP-RUA　/　G1 · O6　/　技能练习",
            summary="下方数字比较初次与冻结技能。每组轨迹都可切换初次、第一轮和最终版本。同一场景下的三个版本共享感知输入。",
            cards=cards,
            tabs=["对照", "练习"],
            links=[
                ["站位明细", "evaluation/matrix.csv"],
                ["物体明细", "objects/evaluation/matrix.csv"],
                ["练习核验", "proof/practice.json"],
            ],
        ),
    )


def rua(root):
    base = root / "pass1"
    s = read(base / "summary.json")
    if read(base / "audit.json")["episodes"] != 720:
        raise ValueError("sensor replay incomplete")
    entries = []
    instructions = {r["task"]: r["instruction"] for r in read(base / "schedule.json")}
    rows = records(base / "summary.csv")
    if len(rows) != 720 or len(s["task"]) != 36:
        raise ValueError("incomplete report")
    for r in rows:
        task = r["task"]
        success = int(r["success"])
        reason = r["reason"]
        tag = "完成" if success else "部分完成" if int(r["completed"]) else "未完成"
        stage = "接触技能" if r["route"] == "relative" else "示范跟踪"
        entries.append(
            dict(
                video="videos/" + r["video"],
                group=labels.category(task),
                title=labels.title(task),
                subtitle=instructions[task],
                key=labels.key(task),
                phase=stage,
                kind="评测",
                scene=r["scene"][-2:],
                id=int(r["id"]),
                tag=tag,
                dev=bool(int(r["development_overlap"])),
                reason=reason,
                detail=f"达成 {r['completed']}/{r['steps']} 步　·　{float(r['sim_seconds']):.2f} / {float(r['limit_s']):g} s　·　{reason}",
                task=task,
                meta=f"pass1/episodes/{int(r['id']):04d}/result.json",
            )
        )
    for group, title in ATTEMPTS.items():
        path = root / ("pilot" if group == "pilot" else "training/" + group)
        for p in sorted(path.glob("*/environment.json")):
            task = read(p)["locoman"]["task"]
            detail = "训练场中的全链路检查，无正式成绩"
            if group != "pilot":
                info = read(p.parent / "experience.json")
                detail = (
                    f"腕部误差 P75 为 {100 * info['palm_p75']:.1f} cm　·　跟踪代理分 {info['confidence']:.3f}"
                )
            entries.append(
                dict(
                    video=f"videos/training/{group}/{p.parent.name}.mp4",
                    group=labels.category(task),
                    kind="练习",
                    title=labels.title(task),
                    subtitle=instructions[task],
                    phase=title,
                    tag="未评分",
                    key=labels.key(task) + " / " + p.parent.name,
                    detail=detail,
                    dev=False,
                    task=task,
                )
            )
    all_ = s["whole"]
    cards = [
        ["完整成功", f"{ratio(all_)}  ·  {all_['pass_at_1']:.2%}"],
        ["平均步骤完成比例", f"{all_['mean_progress']:.2%}"],
        ["排除 5 个开发场景", ratio(s["excluding_development"])],
        ["其余 31 题", ratio(s["other_tasks"])],
    ]
    write(
        root,
        entries,
        dict(
            header="LocoMan-Base　单次尝试",
            label="SP-RUA　/　G1 · O6　/　Qwen3-VL-8B",
            summary="36 题 × 20 个不同初始场景。每场一次，整轮冻结。左目 RGB、编码器与 IMU 用于控制。结果仅代表本地 MuJoCo 适配。",
            cards=cards,
            tabs=["评测", "练习"],
            links=[
                *([["76 秒总览", "overview.mp4"]] if (root / "overview.mp4").is_file() else []),
                ["总图", "pass1/matrix.png"],
                ["报告", "pass1/report.md"],
                *([["后续建议", "pass1/diagnosis.md"]] if (base / "diagnosis.md").exists() else []),
                ["720 场明细", "pass1/summary.csv"],
                ["控制复核", "pass1/audit.json"],
                ["视频清单", "videos/index.csv"],
            ],
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("source", choices=["rua", "onboard"])
    a.add_argument("--root", type=Path)
    opt = a.parse_args()
    (rua if opt.source == "rua" else onboard)(opt.root or Path("results") / opt.source)
