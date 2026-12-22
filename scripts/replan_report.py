"""Offline only. Validate and compare the complete 18 training-validation pairs."""

import argparse
import csv
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.rua.labels import title
from scripts.replan_eval import jobs, prefix
from scripts.subgoal_report import STORE, digest, inspect_trial, pair

VIEWS = ("focus", "revise", "look_low", "look_high")


def root(name):
    path = (STORE / name).resolve()
    if not path.is_relative_to(STORE.resolve()):
        raise ValueError("outside experiment store")
    return path


def check_film(path, n):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-of",
            "json",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate",
            str(path),
        ]
    )
    (stream,) = json.loads(raw)["streams"]
    if (stream["width"], stream["height"], stream["avg_frame_rate"], int(stream["nb_frames"])) != (
        1280,
        720,
        "25/2",
        (n + 3) // 4,
    ):
        raise ValueError(f"bad or incomplete review film: {path}")


def episodes(history):
    """One attempt per physical retreat. Refocusing or changing pitch never counts as a new skill."""
    cuts = [i for i, e in enumerate(history) if e["executed"] == "rescan"]
    for index, start in enumerate(cuts):
        end = cuts[index + 1] if index + 1 < len(cuts) else len(history)
        seq = history[start + 1 : end]
        if not seq:
            yield {"review": None, "skill": None, "initially_blocked": False, "observations": []}
            continue
        chosen = [e for e in seq if "leg" in e["detail"]]
        if len(chosen) > 1:
            raise ValueError("duplicate dispatch")
        event = chosen[0] if chosen else None
        first = seq[0]
        yield {
            "review": first["tick"],
            "skill": event["executed"] if event else None,
            "tick": event["tick"] if event else None,
            "initially_blocked": first["evidence"].get("compiled") == {},
            "observations": [e["executed"] for e in seq if e["executed"] in VIEWS],
        }


def same_prefix(first, second):
    """Verify the interval *before* the live handoff choice, including the physical retreat and all RGB frames."""
    old, new = [read(f / "plan/agent/timeline.json") for f in (first, second)]
    a, b = [next(episodes(log), None) for log in (old, new)]
    if (a is None) != (b is None) or (a and a["review"] != b["review"]):
        raise ValueError("different first intervention")
    n = read(first / "result.json")["control_steps"]
    until = a["review"] if a and a["review"] is not None else n
    if until == n and n != read(second / "result.json")["control_steps"]:
        raise ValueError("early termination mismatch")
    with (
        np.load(first / "local.npz", allow_pickle=False) as left,
        np.load(second / "local.npz", allow_pickle=False) as right,
    ):
        for key in ("body", "hands"):
            if not np.array_equal(left[key][:until], right[key][:until]):
                raise ValueError(f"command mismatch before first rescan decision {key} {first}")
    scan = read(first / "complete.json")["scan"]
    frames = []
    for f in (first, second):
        checks = read(f / "complete.json")["hashes"]
        frames.append(
            {
                name: val
                for name, val in checks.items()
                if name.startswith("input/check_") and int(Path(name).stem.split("_")[-1]) + scan <= until
            }
        )
    if frames[0] != frames[1]:
        raise ValueError(f"camera prefix changed for {second}")
    return until


def analyze(folder, mode, row, lock, cached=0):
    short = inspect_trial(folder, mode, row, lock)
    check_film(folder / "review.mp4", short["steps"])
    log = read(folder / "plan/agent/timeline.json")
    choices = list(episodes(log))
    carried = [d for d in choices if d["skill"]]
    first = carried[0]["tick"] if carried else None
    completed = read(folder / "result.json")["criteria"]["atomic_steps"]
    after = [
        s["name"] for s in completed if s["completed"] and first is not None and s["elapsed"] > first / 50
    ]
    if len(carried) != short["chained"] or any(d["tick"] >= short["steps"] - 1 for d in carried):
        raise ValueError(f"missing subsequent control ticks {folder}")
    changes = read(folder / "changes.json")
    data = {
        "handoffs": choices,
        "rescan_cases": int(bool(choices)),
        "first_dispatch": int(bool(choices and choices[0]["skill"])),
        "initial_blocked": sum(d["initially_blocked"] for d in choices),
        "after_blocked": sum(bool(d["initially_blocked"] and d["skill"]) for d in choices),
        "progress_after": after,
        "with_progress": int(bool(after)),
        "extra_views": sum(len(d["observations"]) for d in choices),
        "loss": sum(c.get("event") == "no_reach_back" for c in changes),
        "feedback": [r["reason"] for e in log for r in e["evidence"].get("rejected", [])],
        "cached_calls": cached,
        "live_calls": short["calls"] - cached,
    }
    if data["live_calls"] < 0:
        raise ValueError("invalid cache count")
    return {**short, **data}


def totals(rows):
    keys = (
        "success",
        "completed",
        "total",
        "steps",
        "calls",
        "live_calls",
        "cached_calls",
        "rescan_cases",
        "rescans",
        "first_dispatch",
        "chained",
        "initial_blocked",
        "after_blocked",
        "extra_views",
        "with_progress",
        "loss",
        "invalid",
    )
    return {
        "count": len(rows),
        **{k: sum(r[k] for r in rows) for k in keys},
        "mean_normalized": mean(r["score"] for r in rows),
        "new_atomic_steps": sum(len(r["progress_after"]) for r in rows),
        "selected": dict(Counter(d["skill"] for r in rows for d in r["handoffs"] if d["skill"])),
        "views": dict(Counter(act for r in rows for d in r["handoffs"] for act in d["observations"])),
        "rejections": dict(Counter(item for r in rows for item in r["feedback"]).most_common()),
    }


def compute(src, dest):
    base = read(src / "agent.json")
    meta = read(dest / "manifest.json")
    matched = bool(meta["base"])
    expected = jobs("validation")
    if meta["jobs"] != expected or [x for x in base["jobs"] if x["suite"] == "long"] != expected:
        raise ValueError("the entire long validation split is required")
    if matched and root(meta["base"]) != src:
        raise ValueError("unrelated fixed replies")
    if not matched and meta["prefixes"]:
        raise ValueError("unexpected cache")
    rows = []
    for row in expected:
        name = row["case"]
        first = src / (name + "_agent")
        second = dest / (name + "_repair")
        expected_prefix = prefix(first) if matched else {}
        if meta["prefixes"].get(name, {}) != expected_prefix:
            raise ValueError("prefix lock mismatch")
        cached = sum(p.endswith("/request.json") for p in expected_prefix)
        left = analyze(first, "agent", row, digest(base))
        right = analyze(second, "repair", row, digest(meta), cached)
        if left["initial"] != right["initial"] or left["scan_actions"] != right["scan_actions"]:
            raise ValueError("different starts")
        if matched:
            if right["initial_decision"] != left["initial_decision"]:
                raise ValueError("opening selection changed")
            if any(
                read(second / "complete.json")["hashes"].get(p) != h
                for p, h in expected_prefix.items()
                if p.endswith(("/response.json", "/raw.txt", "/request.json"))
            ):
                raise ValueError("mismatched fixed replies")
            right["verified_prefix_ticks"] = same_prefix(first, second)
        rows.append({"agent": left, "repair": right})
    return {
        "source": str(src.relative_to(STORE)),
        "matched": matched,
        "controller": digest(meta["sources"]),
        "manifest": digest(meta),
        "arms": {k: totals([r[k] for r in rows]) for k in ("agent", "repair")},
        "pairs": pair(rows, "repair", "agent"),
        "rows": rows,
    }


def export(summary, out):
    """Write stable relative film and timeline links beside the machine-readable results."""
    matched = summary["matched"]
    src = root(summary["source"])
    comparison = "固定前段" if matched else "独立实时推理"
    report = [
        f"# 动作可执行性与重规划对照 · {comparison}",
        "",
        "6 条已知长任务指令各 3 个训练集内部验证起点。使用 LocoMan 原同步循环、原终止和计分逻辑。此表不计入正式测试。",
        "",
        (
            "相同图像和请求才复用旧版回答，截止首次决定退回重扫。若全程没有重扫，全部回答复用。重新运行物理仿真，已核对新决策之前每个身体和手指指令及采集的 RGB。"
            if matched
            else "起点、开局图像和扫描命令相同。新策略从头调用 8B，未复用旧版回答。旧版沿用同一起点的原始实测。"
        ),
        "",
        "| 版本 | 整场成功 | 原子步骤 | 逐场平均分 | 首次重扫后接入 | 全部接入次数 / 重扫次数 | 接入后有新得分的场次 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in [("agent", "原版"), ("repair", "补救版")]:
        a = summary["arms"][key]
        report.append(
            f"| {name} | {a['success']}/{a['count']} | {a['completed']}/{a['total']} | {a['mean_normalized']:.2%} | {a['first_dispatch']}/{a['rescan_cases']} | {a['chained']}/{a['rescans']} | {a['with_progress']} |"
        )
    a = summary["arms"]["repair"]
    diff = summary["pairs"]["progress"]
    report.extend(
        [
            "",
            f"按同起点比较，{len(diff['wins'])} 场步骤分上升，{len(diff['losses'])} 场下降，{len(diff['ties'])} 场不变。整场成败以原始 status 为准。",
            "",
            "每次实际退回重扫只计一次。首次接入的分母为至少有过一次重扫的场次。放大、再观察和改提案不算接入。接入要求选中已编译的物理动作，并有后续控制周期。接入后新得分按原判据记录的首次完成时间统计，时间先后不足以证明因果。",
            "",
            f"补救版有 {a['initial_blocked']} 次重扫在首轮检查时没有可执行动作，后续有 {a['after_blocked']} 次拿到并接入动作。共额外观察或改提案 {a['extra_views']} 次。记录到转运时手指阻力消失 {a['loss']} 次，不能仅据此认定曾拿起物体。",
            "",
            f"补救版共有 {a['calls']} 次模型请求，其中 {a['cached_calls']} 次用缓存，{a['live_calls']} 次为实时请求。{a['steps']:,} 个控制周期精确重放。复核了每场的上游评分及录像帧数。",
            "",
            "## 逐场录像与决策",
            "",
            "| 训练场景 | 指令 | 原版 | 补救版 | 首次接入时刻 | 补救版接入的动作 | 新得分步骤 |",
            "|---|---|---|---|---:|---|---|",
        ]
    )
    rows = []
    for case in summary["rows"]:
        x, y = case["agent"], case["repair"]
        links = []
        for base, data in ((src, x), (out, y)):
            video = Path(os.path.relpath(base / data["video"], out))
            history = video.parent / "plan/agent/timeline.json"
            label = f"{data['completed']}/{data['total']}" + (" 通过" if data["success"] else "")
            links.append(f"[{label}]({video}) · [决策]({history})")
            rows.append(
                {
                    k: data.get(k, "")
                    for k in (
                        "case",
                        "task",
                        "mode",
                        "success",
                        "completed",
                        "total",
                        "score",
                        "reason",
                        "first_dispatch",
                        "rescans",
                        "chained",
                        "with_progress",
                        "loss",
                        "steps",
                        "cached_calls",
                        "live_calls",
                        "verified_prefix_ticks",
                    )
                }
                | {
                    "video": str(video),
                    "timeline": str(history),
                    "executed": " ".join(data["events"]),
                    "progress_after": " | ".join(data["progress_after"]),
                }
            )
        moves = [d for d in y["handoffs"] if d["skill"]]
        since = f"{moves[0]['tick'] / 50:.2f} s" if moves else "—"
        skills = " → ".join(d["skill"] for d in moves) or "—"
        steps = "、".join(y["progress_after"]) or "—"
        report.append(
            f"| {Path(y['case']).name} | {title(y['task'])} | {links[0]} | {links[1]} | {since} | {skills} | {steps} |"
        )
    report.extend(["", f"冻结清单 `{summary['manifest']}`", ""])
    with (out / "trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out / "summary.json", summary)
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--source", default="paired")
    args = p.parse_args()
    dest = root(args.group)
    summary = compute(root(args.source), dest)
    export(summary, dest)
    print(dest / "REPORT.md")
    print(summary["arms"])
    print(summary["pairs"])


if __name__ == "__main__":
    main()
