"""Format live upstream results and video links. No alternate scores or partial-credit metrics."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua import labels
from scripts.experience_rua import RUN, UPSTREAM, batch, locked, summarize
from scripts.experience_upstream import load


def require_valid(summary, count):
    if (
        summary["planned"] != count
        or summary["completed"] != count
        or not summary["batch_complete"]
        or summary["smoke_test"]
        or summary["infrastructure_errors"]
        or summary["valid_trials"] != count
        or summary["successes"] + summary["failures"] != count
    ):
        raise ValueError("retain raw upstream record. Never publish an incomplete Pass@1 as a full run")


def write_csv(path, rows):
    fields = list(rows[0])
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def metric_fields(summary):
    return {
        k: summary[k]
        for k in (
            "planned",
            "valid_trials",
            "successes",
            "failures",
            "success_rate",
            "mean_success_steps",
            "infrastructure_errors",
        )
    }


def breakdown(episodes, dest):
    _, metrics, _ = load()
    groups = defaultdict(list)
    for item in episodes:
        groups[item["task"]].append(item)
    expected = {f"{group}/task{j}" for group in labels.GROUPS for j in range(1, 7)}
    if set(groups) != expected:
        raise ValueError("task list differs")
    by_task = []
    by_group = []
    for group, (category, _) in labels.GROUPS.items():
        subset = []
        for j in range(1, 7):
            key = f"{group}/task{j}"
            rows = groups[key]
            if sorted(r["scene"] for r in rows) != [f"scene_{i:02d}" for i in range(20)]:
                raise ValueError("missing or duplicate scene")
            summary = metrics.build_summary(rows, 20)
            require_valid(summary, 20)
            place = dest / "by_task" / key
            place.mkdir(exist_ok=True, parents=True)
            metrics.save_summary(place, summary)
            by_task.append(
                dict(
                    task=key,
                    name=labels.title(key),
                    instruction=rows[0]["instruction"],
                    **metric_fields(summary),
                )
            )
            subset.extend(rows)
        summary = metrics.build_summary(subset, 120)
        require_valid(summary, 120)
        by_group.append(dict(category=group, name=category, **metric_fields(summary)))
    return by_task, by_group


def videos(root, episodes):
    folder = root.parent / "videos"
    with (folder / "pass1.csv").open() as f:
        items = list(csv.DictReader(f))
    table = {r["file"]: r for r in items}
    if len(items) != 720 or len(table) != 720:
        raise ValueError("incomplete video catalog")
    for row in episodes:
        name = labels.video_name(row)
        meta = table[name]
        path = folder / name
        source = batch.folder(root, row) / "complete.json"
        if (
            meta["decoded"] != "True"
            or path.stat().st_size != int(meta["bytes"])
            or meta["trajectory_sha256"] != read(source)["hashes"]["archive.npz"]
            or meta["sha256"] != read(path.with_suffix(".json"))["mp4"]
        ):
            raise ValueError(f"wrong video {name}")
    return table


def text_rate(d):
    return f"{d['successes']}/{d['valid_trials']}（{d['success_rate']:.2%}）"


def report(root, *, final=False):
    schedule = locked(root)
    result = summarize(root)
    require_valid(result, 720)
    tasks, cats = breakdown(result["episodes"], root)
    write_csv(root / "tasks.csv", tasks)
    write_csv(root / "categories.csv", cats)
    archive = videos(root, schedule) if final else None
    rows = []
    for spec, item in zip(schedule, result["episodes"], strict=True):
        fields = (
            "task",
            "scene",
            "instruction",
            "valid_trial",
            "status",
            "reason",
            "timeout_seconds",
            "sim_seconds",
            "control_steps",
            "physics_steps",
        )
        if (item["task"], item["scene"]) != (spec["task"], spec["scene"]):
            raise ValueError("order differs")
        row = dict(
            id=spec["id"],
            **{k: item[k] for k in fields},
            result=f"episodes/{spec['id']:04d}/result.json",
            historical_development_overlap=spec["development_overlap"],
        )
        if final:
            name = labels.video_name(spec)
            row.update(video="../videos/" + name, video_sha256=archive[name]["sha256"])
        rows.append(row)
    write_csv(root / "scenes.csv", rows)
    link = f"https://github.com/LocoManBench/LocoMan/blob/{UPSTREAM['revision']}/README.zh-CN.md#rua-评测规则"
    manifest = read(root / "manifest.json")
    mean = result["mean_success_steps"]
    timing = (
        "没有成功场次，上游未计算平均控制周期。"
        if mean is None
        else f"成功场次平均使用 {mean:.2f} 个控制周期。"
    )
    lines = [
        "# LocoMan-Base 与 G1＋灵心 O6 的本地 RUA 测试",
        "",
        f"**Pass@1 为 {text_rate(result)}**。{result['failures']} 场未完成，基础设施错误 {result['infrastructure_errors']} 场。{timing}",
        "",
        "全量覆盖 36 项任务，每题 20 个官方初始场景，每个场景连续执行一次。没有补跑、跨轮拼接或现场人工干预。只统计整题完成，没有测 Pass@5 和 Pass@10。",
        "",
        "[上游汇总](metrics.txt) · [原始 JSON](summary.json) · [36 题明细](tasks.csv) · [逐场记录](scenes.csv) · [冻结清单](manifest.json) · [封存记录](sealed.json)",
        "",
        "## 按类别查看",
        "",
        "| 类别 | 整题成功 | 未完成 |",
        "|---|---:|---:|",
        *[f"| {r['name']} | {text_rate(r)} | {r['failures']} |" for r in cats],
        "",
        "## 36 项任务",
        "",
        "| 任务 | 内容 | 整题成功 | 未完成 |" + (" 录像 |" if final else ""),
        "|---|---|---:|---:|" + ("---|" if final else ""),
    ]
    for row in tasks:
        task = row["task"]
        video = f" [全部 20 场](../videos/pass1/{task}/) |" if final else ""
        lines.append(
            f"| [{task}](by_task/{task}/metrics.txt) | {row['name']} | {text_rate(row)} | {row['failures']} |{video}"
        )
    lines.extend(
        [
            "",
            "## 统计与设备边界",
            "",
            f"遵循 [LocoMan RUA 规则]({link})。正式执行直接调用上游 warmup 和 run_loop。全部及分组汇总均由上游 metrics.build_summary 生成。分类与任务表仅对同一批记录分组。原子步骤和训练反馈不参与整题成功率计算。",
            "",
            "每次预热 0.4 秒，之后按仿真时钟计时。每题总时限来自 eval_timeouts.json 的两倍，含 185 个周期的侧倾观测。推理时暂停物理。仿真为 2 kHz，控制为 50 Hz。需要保持成功状态的任务按原判据执行到时限。",
            "",
            "本地使用宇树 G1、灵心 O6、Sparse5 与连续手指伺服，替换原版机器人配置、站姿和 SONIC 控制器。上游文本中的 SONIC control step 是固定字段名，此处指一次 20 毫秒控制周期。观测来自第一视角左目 RGB、相机标定、关节与手指编码器、IMU 和指令。未向策略传入物体真值、场景编号或判据反馈。该运行不代表官方认证或原版控制器复现。",
            "",
            "训练采用 216 条官方示范，包含同指令检索。此前五项开发实验接触过各自的 scene_10，旧版也测试过完整基准。本轮保留全部 720 场及五个重合起点，未以盲测或新任务泛化名义报告。此前工程轮有 94 场日志中断，整轮均未用于此处的成绩。",
            "",
            f"控制提交为 `{manifest['code']}`，上游提交为 `{manifest['official_revision']}`。数据修订为 `{manifest['dataset']}`。",
            "",
            f"冻结清单 SHA-256 为 `{checksum(root / 'manifest.json')}`，封存清单 SHA-256 为 `{checksum(root / 'sealed.json')}`。",
        ]
    )
    if final:
        audit = read(root / "audit.json")
        world = read(root / "world_check.json")
        trace = read(root / "replay_check.json")
        if (
            not audit["exact"]
            or not world["all_matched"]
            or not trace["all_matched"]
            or any(r["episodes"] != 720 for r in (audit, world, trace))
            or trace["summary"] != checksum(root / "summary.json")
            or trace["seal"] != checksum(root / "sealed.json")
            or trace["states"] != audit["ticks"] + 720
        ):
            raise ValueError("integrity check incomplete")
        lines += [
            "",
            "## 归档核对",
            "",
            f"从 [机载记录与缓存回复](audit.json) 复算的 {audit['ticks']:,} 个控制周期与实际命令逐项相同。复算使用原始模型回复，没有重新采样模型。以 [已保存的状态](replay_check.json) 再次调用上游调度和判据，720 场的状态、判停时刻和任务判据输出均相符。回放没有重新控制机器人。全部场景均通过 [非机器人动力学核查](world_check.json)。",
            "",
            "[720 个视频](../videos/pass1.csv) 均已逐帧解码，包含失败。两路画面均为事后渲染，第三人称视角只供查看。",
        ]
    (root / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RUN)
    p.add_argument("--final", action="store_true", help="also require audit receipts and all videos")
    opt = p.parse_args()
    report(opt.root.resolve(), final=opt.final)
