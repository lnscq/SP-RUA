"""Grade only sealed Base traces. No VLM requests, controller calls or physics rollouts."""

import argparse
import csv
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from s2b.locoman.audit import rescore
from s2b.locoman.episode import jsonable
from s2b.locoman.freeze import checksum
from s2b.locoman.scene import TASKS, WARMUP, validate_progress
from s2b.model import DT
from s2b.onboard.reflect import read

from . import backend, batch, labels, reference


def score(root, row, digest):
    path = batch.folder(root, row)
    if batch.verify_case(root, row) != digest:
        raise ValueError("unsealed files")
    spec = read(path / "environment.json")
    meta = read(path / "complete.json")
    w = backend.world(spec)
    with np.load(path / "archive.npz", allow_pickle=False) as data:
        qpos, qvel = data["qpos"], data["qvel"]
    if not all(np.isfinite(x).all() for x in (qpos, qvel)):
        raise ValueError("invalid first attempt")
    outcome = reference.terminal(w, qpos, qvel)
    criteria = outcome["criteria"]
    count = validate_progress(criteria)
    n = outcome["control_steps"]
    result = jsonable(
        dict(
            **spec["locoman"],
            **outcome,
            valid_trial=True,
            completed=count,
            normalized_score=criteria["normalized_score"],
            settle_seconds=WARMUP * DT,
            id=row["id"],
            development_overlap=row["development_overlap"],
            route=meta["route"],
            program=meta["program"],
            control_sha256=digest,
        )
    )
    short = dict(time=np.arange(n + 1) * DT, qpos=qpos[: n + 1], qvel=qvel[: n + 1])
    again = rescore(w, path, short, result)
    if not again["matched"]:
        raise ValueError(f"independent criterion mismatch {path}")
    if result["persistent"] and result["status"] == "success" and n != len(qpos) - 1:
        raise ValueError("successful persistent task not held to time limit")
    batch.atomic(path / "result.json", result)
    batch.atomic(path / "rescore.json", jsonable(again))
    return record(path, result)


def record(path, r):
    c = r["criteria"]
    decision = read(path / "plan/decision.json")
    gaze = read(path / "gaze.json")
    scan = read(path / "complete.json")["scan"]
    used = [v for v in gaze if v["sample"] + scan < r["control_steps"]]
    success = r["status"] == "success"
    return dict(
        id=r["id"],
        category=r["task"].split("/")[0],
        task=r["task"],
        scene=r["scene"],
        development_overlap=int(r["development_overlap"]),
        success=int(success),
        normalized_score=r["normalized_score"],
        completed=r["completed"],
        steps=c["max_score"],
        reason=r["reason"],
        persistent=int(r["persistent"]),
        first_success_s=r["first_success_s"],
        sim_seconds=r["sim_seconds"],
        limit_s=r["seconds"],
        route=r["route"],
        program=r["program"],
        retrieval_reason=decision.get("reason", ""),
        looks=len(used),
        feedback_updates=sum(np.any(np.asarray(v["delta"]) != 0).item() for v in used),
        initial_goal=int(c["initial_goal_satisfied"]),
        double_support=int(all(r["feet_on_floor_after_warmup"])),
        video=labels.video_name(r),
        rescore=1,
    )


def summarize(rows):
    n = len(rows)
    success = sum(r["success"] for r in rows)

    def avg(key):
        return sum(r[key] for r in rows) / n if n else None

    return dict(
        n=n,
        success=success,
        pass_at_1=avg("success"),
        mean_progress=avg("normalized_score"),
        completed_steps=sum(r["completed"] for r in rows),
        total_steps=sum(r["steps"] for r in rows),
        partial=sum(r["completed"] > 0 and not r["success"] for r in rows),
        initial_goal=sum(r["initial_goal"] for r in rows),
        double_support=sum(r["double_support"] for r in rows),
        lost_goal=sum(r["first_success_s"] is not None and not r["success"] for r in rows),
        failure_reasons=dict(Counter(r["reason"] for r in rows if not r["success"])),
        with_updates=sum(bool(r["feedback_updates"]) for r in rows),
        rescored=sum(r["rescore"] for r in rows),
    )


def breakdown(rows, col):
    return {k: summarize([r for r in rows if r[col] == k]) for k in dict.fromkeys(r[col] for r in rows)}


def aggregate(rows):
    if len(rows) != 720 or len(set((r["task"], r["scene"]) for r in rows)) != 720:
        raise ValueError("all 720 trials including failures are required")
    tasks = breakdown(rows, "task")
    if len(tasks) != 36 or any(r["n"] != 20 for r in tasks.values()):
        raise ValueError("unequal coverage")
    if sum(r["development_overlap"] for r in rows) != 5:
        raise ValueError("development controls missing")
    return dict(
        whole=summarize(rows),
        excluding_development=summarize([r for r in rows if not r["development_overlap"]]),
        development=summarize([r for r in rows if r["development_overlap"]]),
        practiced_other_scenes=summarize(
            [r for r in rows if not r["development_overlap"] and r["task"] in TASKS.values()]
        ),
        other_tasks=summarize([r for r in rows if r["task"] not in TASKS.values()]),
        category=breakdown(rows, "category"),
        task=tasks,
        route=breakdown(rows, "route"),
        program=breakdown(rows, "program"),
        scene=breakdown(rows, "scene"),
    )


def csv_write(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def line(name, r):
    return f"| {name} | {r['success']}/{r['n']} | {r['pass_at_1']:.2%} | {r['mean_progress']:.2%} | {r['partial']} |"


def report(root, records, summary):
    manifest = read(root / "manifest.json")
    total = summary["whole"]
    title = [
        "# LocoMan-Base 单次尝试评测",
        "",
        f"**完整成功 {total['success']}/{total['n']}，Pass@1 为 {total['pass_at_1']:.2%}。** "
        f"平均步骤完成比例 {total['mean_progress']:.2%}，另有 {total['partial']} 场完成部分步骤。",
        "",
        "这是 G1、灵心 O6、Sparse5 和 Qwen3-VL-8B 的本地 MuJoCo 适配结果。使用改装机器人的站姿与伺服器，未经官方认证。未测 Pass@5 或 Pass@10。",
        "",
        "[打开视频索引](../index.html) · [720 场明细](summary.csv) · [冻结清单](manifest.json) · [轨迹封存](sealed.json)",
        "",
    ]
    table = ["| 范围 | 完整成功 | Pass@1 | 平均进度 | 部分完成 |", "|---|---:|---:|---:|---:|"]
    lines = [*title, "## 开发场景与其余场景", "", *table]
    for name, k in [
        ("全部场景", "whole"),
        ("排除五个练过的初始场景", "excluding_development"),
        ("练过的五个初始场景", "development"),
        ("同五题的其余场景", "practiced_other_scenes"),
        ("其他 31 题", "other_tasks"),
    ]:
        lines.append(line(name, summary[k]))
    lines += [
        "",
        "五个开发场景均为早期独立试验中的 scene_10。其余场景仍可能与训练示范共享布局或指令。所有 36 题都有示范，不能由此推断对新指令或真机的泛化。",
        "",
        "## 各类别",
        "",
        *table,
    ]
    for k, r in summary["category"].items():
        lines.append(line(labels.GROUPS[k][0], r))
    lines += ["", "## 各任务", "", *table]
    for task, r in summary["task"].items():
        lines.append(line(labels.key(task) + " " + labels.title(task) + " · " + task, r))
    lines += ["", "## 实际使用的技能", "", *table]
    for name, r in summary["route"].items():
        lines.append(line({"demonstration": "检索并跟踪示范", "relative": "相对接触技能"}[name], r))
    lines += [
        "",
        "路线由首帧和指令自动决定。两组的任务难度不同，组间成功率差异不能当成替换策略后的因果效果。",
        "",
        "## 失败分布",
        "",
    ]
    for reason, n in sorted(total["failure_reasons"].items(), key=lambda item: -item[1]):
        lines.append(f"- {reason} 共 {n} 场")
    lines += [
        "",
        f"有 {total['lost_goal']} 场中途达到成功条件但未保持到结束。有 {total['with_updates']} 场在判停前触发非零视觉修正。",
        "",
        "## 方法和核验",
        "",
        f"- 36 题每题 20 个初始场景。每场只执行一次。预热 {WARMUP * DT:g} 秒，左右侧倾观测计入两倍基准时限。以仿真时钟计时。",
        f"- 先在五题练习中形成相对技能库，再用 {manifest['examples']} 条官方训练示范进行 {manifest['training_attempts']} 次重定向练习。评测中冻结 8B、跟踪器、技能库及提示词。",
        "- 策略使用任务文字、机载左目 RGB、相机标定、编码器和 IMU。全局物体状态用于仿真、事后评分和渲染。没有按题给出人工接触提示。",
        "- 先把所有场景执行到各自时限，再用发布的调度循环和原任务判据确定停止帧。首次达成即可判停的任务只计到首次达成。要求持续成功的任务需保持到时限。视频在判停帧结束。",
        f"- 另行从存档复算，{total['rescored']}/720 场的终止帧、成败、归一化进度和步骤时间一致。初始时已达标 {total['initial_goal']} 场，预热后双脚着地 {total['double_support']} 场。",
        f"- 代码版本 `{manifest['code']}`，数据修订 `{manifest['dataset']}`。",
        f"- 冻结清单 SHA-256 为 `{checksum(root / 'manifest.json')}`，轨迹封存 SHA-256 为 `{checksum(root / 'sealed.json')}`。",
        "",
    ]
    (root / "report.md").write_text("\n".join(lines))
    csv_write(root / "summary.csv", records)
    csv_write(
        root / "tasks.csv",
        [
            dict(task=t, **{k: v for k, v in s.items() if k != "failure_reasons"})
            for t, s in summary["task"].items()
        ],
    )
    batch.atomic(root / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=batch.DEFAULT)
    p.add_argument("--workers", type=int, default=18)
    opt = p.parse_args()
    root = opt.root
    digests = batch.sealed(root)
    schedule = batch.locked(root)
    reference.upstream()
    records = []
    errors = {}
    with ProcessPoolExecutor(opt.workers) as pool:
        tasks = {pool.submit(score, root, row, digests[str(row["id"])]): row["id"] for row in schedule}
        for f in as_completed(tasks):
            try:
                records.append(f.result())
            except Exception:
                errors[str(tasks[f])] = traceback.format_exc()
                print("score error", tasks[f], errors[str(tasks[f])][-620:], flush=True)
            if (len(records) + len(errors)) % 10 == 0:
                print(len(records), "graded", len(errors), "errors", flush=True)
                batch.atomic(
                    root / "grading.json", dict(graded=len(records), planned=len(schedule), errors=errors)
                )
    if errors:
        raise RuntimeError("see grading.json")
    records.sort(key=lambda r: r["id"])
    summary = aggregate(records)
    report(root, records, summary)
    print(summary["whole"], flush=True)


if __name__ == "__main__":
    main()
