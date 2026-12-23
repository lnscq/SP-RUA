"""Binary LocoMan Pass@1 and separate publisher-defined, ordered long-horizon progress."""

import math
from collections import Counter
from statistics import median
from unittest.mock import patch

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua import labels
from scripts.continuation_rua import RUN, batch, rua, sources
from scripts.experience_rua_report import breakdown, metric_fields, require_valid, text_rate, write_csv

# The adapter registers the pinned publisher package before the import.
# isort: split
from eval.sync_eval_mujoco_gr00t.scoring import progress_summary, validate_progress

LH = "Long-Horizon-Execution"


def subgoals(r):
    """Read only the final archived checker record, never the VLM's goals or estimates."""
    c = r["criteria"]
    n = validate_progress(c)
    steps = c["step_results"]
    total = len(steps)
    if not (
        r["valid_trial"]
        and r["status"] in ("fail", "success")
        and r["task"].startswith(LH + "/")
        and c["scoring_revision"] == "ordered_prompt_subtasks_v1"
        and c["atomic_steps"] == steps
        and r["completed_atomic_steps"] == c["completed_atomic_steps"] == n
        and r["total_atomic_steps"] == c["total_atomic_steps"] == total
        and (r["status"] == "success") == c["success"] == (n == total)
        and r["score"] == r["normalized_score"] == c["normalized_score"]
    ):
        raise ValueError("inconsistent long-horizon record")
    last = 0
    for s in steps:
        t = s["elapsed"]
        if s["completed"]:
            if not last < t <= r["sim_seconds"]:
                raise ValueError("subgoal timestamp outside its ordered attempt")
            last = t
        elif t is not None:
            raise ValueError("unearned milestone has a completion time")
    return steps


def credit(rows):
    """The publisher averages per-trial fractions. Also expose the raw count across trials."""
    if not rows:
        raise ValueError("empty sample")
    for r in rows:
        subgoals(r)
    progress = progress_summary(rows)
    earned = sum(r["completed_atomic_steps"] for r in rows)
    possible = sum(r["total_atomic_steps"] for r in rows)
    scores = [r["normalized_score"] for r in rows]
    if progress["scored_trials"] != len(rows) or not math.isclose(
        progress["mean_completion"], math.fsum(scores) / len(rows), abs_tol=1e-12
    ):
        raise ValueError("publisher aggregation mismatch")
    return {
        **progress,
        "earned_steps": earned,
        "possible_steps": possible,
        "pooled_rate": earned / possible,
        "full": scores.count(1),
        "partial": sum(0 < score < 1 for score in scores),
        "zero": scores.count(0),
    }


def long_task(rows):
    if len({r["task"] for r in rows}) != 1 or len({r["scene"] for r in rows}) != len(rows):
        raise ValueError("task mismatch or duplicate start")
    report = credit(rows)
    records = [r["criteria"]["step_results"] for r in rows]
    names = [s["name"] for s in records[0]]
    if any([s["name"] for s in rec] != names for rec in records):
        raise ValueError("checklist changed between starts")
    reached = len(rows)
    goals = []
    for j, name in enumerate(names):
        times = [rec[j]["elapsed"] for rec in records if rec[j]["completed"]]
        if not math.isclose(len(times) / len(rows), report[f"step_{j + 1}_rate"]):
            raise ValueError("step rate mismatch")
        goals.append(
            {
                "step": j + 1,
                "name": name,
                "reached": reached,
                "completed": len(times),
                "stopped_here": reached - len(times),
                "median_elapsed_s": median(times) if times else None,
            }
        )
        reached = len(times)
    dist = Counter(r["completed_atomic_steps"] for r in rows)
    task = rows[0]["task"]
    return {
        "task": task,
        "name": labels.title(task),
        **report,
        "success_rate": report["full"] / len(rows),
        "distribution": [dist[j] for j in range(len(names) + 1)],
        "goals": goals,
    }


def compare(now, before):
    """Matched binary transitions on identical resets. No old data enters new scores."""
    pairs = Counter()
    for a, b in zip(now, before, strict=True):
        keys = ("task", "scene", "xml_sha256", "camera_sha256", "seconds", "instruction")
        if any(a[k] != b[k] for k in keys) or not a["valid_trial"] or not b["valid_trial"]:
            raise ValueError("not a matched valid start")
        if a["status"] not in ("fail", "success") or b["status"] not in ("fail", "success"):
            raise ValueError("invalid status")
        pairs[b["status"], a["status"]] += 1
    up, down = pairs["fail", "success"], pairs["success", "fail"]
    prior = pairs["success", "success"] + down
    return {
        "prior_successes": prior,
        "prior_rate": prior / len(now),
        "delta_pp": (up - down) * 100 / len(now),
        "gained": up,
        "lost": down,
        "both_success": pairs["success", "success"],
        "both_failed": pairs["fail", "fail"],
    }


def is_long(item):
    return item["task"].startswith(LH + "/")


def initial_pairs(schedule):
    """Check the sealed comparison inputs, including the actual three RGB images."""
    seals = {base: batch.sealed(base) for base in (RUN, rua.RUN)}
    matches = 0
    for row in schedule:
        pair = []
        for base, sealed in seals.items():
            path = batch.folder(base, row) / "complete.json"
            if checksum(path) != sealed[str(row["id"])]:
                raise ValueError(f"changed comparison source {path}")
            keys = {
                "environment.json",
                "chunks/000000_observation.npz",
                "input/calibration.json",
                "input/observation.json",
            }
            hashes = read(path)["hashes"]
            pair.append({k: v for k, v in hashes.items() if k in keys or k.startswith("input/rgb_")})
        if len(pair[0]) == 7 and pair[0] == pair[1]:
            matches += 1
    return matches


def subset(rows, prefix):
    return [x for x in rows if x["task"] == prefix or x["task"].startswith(prefix + "/")]


def paired_scores(current, prior):
    current_long = subset(current, LH)
    totals = credit(current_long)
    long_tasks = [long_task(subset(current, f"{LH}/task{j}")) for j in range(1, 7)]
    if (
        totals["scored_trials"] != 120
        or totals["possible_steps"] != 280
        or any(t["scored_trials"] != 20 for t in long_tasks)
    ):
        raise ValueError("expected 120 complete trials and 280 step records")
    return {
        "long_horizon": totals,
        "prior_long_horizon": credit(subset(prior, LH)),
        "long_tasks": long_tasks,
        "paired": compare(current, prior),
    }


def marks(r):
    return f"{r['completed_atomic_steps']}/{r['total_atomic_steps']}"


def write_tables(root, schedule, current, prior, reviews, report):
    write_csv(root / "tasks.csv", report["tasks"])
    write_csv(root / "categories.csv", report["categories"])
    scenes, steps, tasks = [], [], []
    for spec, r, old in zip(schedule, current, prior, strict=True):
        key = spec["id"]
        verified = reviews["checked"][str(key)]
        folder = batch.folder(root, spec).relative_to(root)
        video = str(folder / "review.mp4")
        info = {
            "id": key,
            "task": r["task"],
            "name": labels.title(r["task"]),
            "scene": r["scene"],
            "status": r["status"],
            "reason": r["reason"],
            "prior_status": old["status"],
            "completed_steps": r["completed_atomic_steps"],
            "total_steps": r["total_atomic_steps"],
            "normalized_score": r["normalized_score"],
            "seconds": r["sim_seconds"],
            "timeout_seconds": r["timeout_seconds"],
            "control_steps": r["control_steps"],
            "qwen_queries": verified["control"]["requests"],
            "program": r["program"],
            "historical_development_overlap": spec["development_overlap"],
            "video": video,
            "result": str(folder / "result.json"),
            "video_sha256": verified["video"],
            "decoded_frames": verified["frames_decoded"],
        }
        scenes.append(info)
        if is_long(r):
            for s in subgoals(r):
                steps.append(
                    {
                        "id": key,
                        "task": r["task"],
                        "scene": r["scene"],
                        **s,
                        "trial_points": marks(r),
                        "normalized_score": r["normalized_score"],
                        "status": r["status"],
                        "video": video,
                        "result": info["result"],
                    }
                )
    for t in report["long_tasks"]:
        tasks.append(
            {
                **{k: v for k, v in t.items() if k not in ("distribution", "goals")},
                **{
                    f"exactly_{i}": t["distribution"][i] if i < len(t["distribution"]) else None
                    for i in range(4)
                },
                **{
                    f"step_{j}_{col}": t["goals"][j - 1][col] if j <= t["max_score"] else None
                    for j in range(1, 4)
                    for col in ("name", "completed", "median_elapsed_s")
                },
            }
        )
    write_csv(root / "scenes.csv", scenes)
    write_csv(root / "long_horizon.csv", tasks)
    write_csv(root / "subgoals.csv", steps)
    write_csv(root / "long_scenes.csv", [x for x in scenes if is_long(x)])
    return scenes


def video_index(root, scenes, tasks):
    intro = [
        "# 全部 720 场录像",
        "",
        "点击场景编号看视频，点击结果查看判题原始记录。所有时间均为仿真秒数。",
        "",
    ]
    lines = []
    for t in tasks:
        key = t["task"]
        tag = key.replace("/", "-").lower()
        intro.append(f"- [{labels.key(key)}　{t['name']}](#{tag})")
        lines.extend(
            [
                "",
                f"## {key.replace('/', '-')}",
                "",
                f"**{t['name']}**　{text_rate(t)}",
                "",
                "| 场景与录像 | 整题结果 | 完成步骤 | 控制时长（秒） | Qwen 请求 |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for r in subset(scenes, key):
            status = "通过" if r["status"] == "success" else "未过"
            lines.append(
                f"| [{r['scene']}]({r['video']}) | [{status}]({r['result']}) | "
                f"{r['completed_steps']}/{r['total_steps']} | {r['seconds']:.2f} | {r['qwen_queries']} |"
            )
    (root / "videos.md").write_text("\n".join([*intro, *lines]) + "\n")


def partial_timing(root, scenes):
    """Overlay the official last credited time on the recorded actions only after scoring."""
    result = []
    for scene in scenes:
        if not is_long(scene) or not 0 < scene["normalized_score"] < 1:
            continue
        r = read(root / scene["result"])
        last = subgoals(r)[r["completed_atomic_steps"] - 1]
        src = (root / scene["result"]).parent / "plan/agent/timeline.json"
        later = [e["executed"] for e in read(src) if e["tick"] * r["control_dt"] > last["elapsed"]]
        result.append(
            {
                "task": r["task"],
                "scene": r["scene"],
                "last_goal": last["name"],
                "elapsed": last["elapsed"],
                "remaining": round(r["timeout_seconds"] - last["elapsed"], 2),
                "later_actions": later,
                "timeline": str(src.relative_to(root)),
                "video": scene["video"],
            }
        )
    return result


def markdown(root, report, scenes):
    overall, paired = report["overall"], report["paired"]
    long, prev = report["long_horizon"], report["prior_long_horizon"]
    verifies = report["verification"]
    reasons = report["failure_reasons"]
    top = max(report["tasks"], key=lambda t: t["delta_pp"])
    others = paired["gained"] - paired["lost"] - (top["gained"] - top["lost"])
    lines = [
        "# LocoMan-Base 全量复测 · G1 + 灵心 O6",
        "",
        (
            f"**Pass@1 为 {text_rate(overall)}**，与上一轮相同起点的 {paired['prior_successes']}/720"
            f"（{paired['prior_rate']:.2%}）相比，变化为 {paired['delta_pp']:+.2f} 个百分点。"
            f"有 {paired['gained']} 场由未过转为通过，{paired['lost']} 场由通过转为未过。"
        ),
        "",
        (
            "每题 20 个官方起点，每个起点一次，36 题共 720 场。主表只统计整题成功。"
            "上轮指经验库版的 720 场完整测试，只用于同起点对照。两个版本之间有多项变化，不能单独归因到某一项改动。"
        ),
        "",
        (
            "[全量结果图](matrix.png) · [Excel 与回放链接](results.xlsx) · [36 题明细](tasks.csv) · "
            "[全部录像](videos.md) · [逐场 CSV](scenes.csv) · [上游汇总](metrics.txt) · "
            "[完整数据](summary.json) · [复核记录](reviews.json)"
        ),
        "",
        "## 六类整题成功率",
        "",
        "| 类别 | 本轮 | 上轮 | 变化（百分点） | 新增成功 | 失去成功 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in report["categories"]:
        lines.append(
            f"| {c['name']} | {text_rate(c)} | {c['prior_successes']}/120（{c['prior_rate']:.2%}）"
            f" | {c['delta_pp']:+.2f} | {c['gained']} | {c['lost']} |"
        )
    lines.extend(
        [
            "",
            (
                f"单题净增最多的是“{top['name']}”，从 {top['prior_successes']}/20 到 {top['successes']}/20。"
                f"其余 35 题合计净变化 {others:+d} 场。"
            ),
            "",
            (
                f"上游记录的 {overall['failures']} 场失败中，{reasons.get('timeout', 0)} 场超时，"
                f"{reasons.get('left_target_after_success', 0)} 场曾满足条件后离开目标区域，"
                f"{reasons.get('robot_fell', 0)} 场跌倒。"
            ),
            "",
            "## 长序列执行的部分得分",
            "",
            (
                f"120 场中有 **{long['full']} 场全部完成**，{long['partial']} 场只完成一部分，"
                f"{long['zero']} 场没有完成第一步。每场先算完成步数占比，再按场平均得到 "
                f"**{long['mean_completion']:.2%}**，上轮为 {prev['mean_completion']:.2%}。"
                f"把每个步骤等权合并是 {long['earned_steps']}/{long['possible_steps']}（{long['pooled_rate']:.2%}）。"
                "后者会给三步任务更高权重，仅作补充。"
            ),
            "",
            (
                "判题器按顺序记录每一步首次达成的时刻。已经满足的下一步需要重新达成。"
                "二步题只做完一步得 1/2，三步题只做完一步得 1/3。模型自己的步骤数、口头判断和补救次数都不计分。"
                "分布列互斥，表示恰好完成相应步数的场次，横线表示该题没有第三步。"
            ),
            "",
            "| 任务 | 整题成功 | 场均得分 | 0 步 | 1 步 | 2 步 | 3 步 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t in report["long_tasks"]:
        dist = " | ".join(str(x) for x in t["distribution"] + ["—"] * (3 - t["max_score"]))
        lines.append(
            f"| {labels.key(t['task'])} {t['name']} | {t['full']}/20 | {t['mean_completion']:.2%} | {dist} |"
        )
    lines.extend(
        [
            "",
            "### 各子目标达成情况",
            "",
            (
                "“前置满足”表示已完成全部前置步骤的场次。第一步的分母是该题的全部 20 场。"
                "“止于此步”表示该步是本场首个未完成的子目标。时间是达成该步的场次从开始到判定达成的中位秒数。"
            ),
            "",
            "| 题号 | 官方子目标 | 前置满足 | 达成 | 止于此步 | 时间（秒） |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for t in report["long_tasks"]:
        for g in t["goals"]:
            tm = "—" if g["median_elapsed_s"] is None else f"{g['median_elapsed_s']:.2f}"
            lines.append(
                f"| {labels.key(t['task'])} | {g['step']}. {g['name']} | {g['reached']} | "
                f"{g['completed']} | {g['stopped_here']} | {tm} |"
            )
    lines.extend(
        [
            "",
            (
                "[六题分数](long_horizon.csv) · [120 场明细](long_scenes.csv) · "
                "[280 个步骤及时间](subgoals.csv)"
            ),
            "",
            "### 长程录像样例",
            "",
            "[六题回放合辑](long_horizon.mp4)固定展示每题的 scene_00，视频旁列出 20 场统计。每段加速至 12 秒，标明倍速。",
            "",
            "以下按任务和得分档各取编号最小的一场，所有录像见[完整索引](videos.md)。",
            "",
        ]
    )
    for t in report["long_tasks"]:
        links = {}
        for row in subset(scenes, t["task"]):
            n = row["completed_steps"]
            links.setdefault(n, f"[{row['scene']} 得 {n}/{row['total_steps']}]({row['video']})")
        lines.append(f"- {t['name']}　" + " · ".join(links[n] for n in sorted(links)))
    if report["partial_timing"]:
        lines.extend(
            [
                "",
                "### 部分完成后还剩多少时间",
                "",
                "以下列出每一场只获得部分分数的录像。剩余时限按最后一个达成的官方子目标计算。动作日志只供事后查看，不参与评分。",
                "",
                "| 题号 | 场景与录像 | 最后完成的步骤 | 达成时刻（秒） | 剩余时限（秒） | 后续决策次数 |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for p in report["partial_timing"]:
            lines.append(
                f"| {labels.key(p['task'])} | [{p['scene']}]({p['video']}) | {p['last_goal']} | "
                f"{p['elapsed']:.2f} | {p['remaining']:.2f} | [{len(p['later_actions'])}]({p['timeline']}) |"
            )
    lines.extend(
        [
            "",
            "## 全部 36 题",
            "",
            "| 编号 | 任务与录像 | 整题成功 | 上轮成功 | 变化（场） |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for t in report["tasks"]:
        tag = t["task"].replace("/", "-").lower()
        lines.append(
            f"| {labels.key(t['task'])} | [{t['name']}](videos.md#{tag}) | {text_rate(t)} | "
            f"{t['prior_successes']}/20 | {t['gained'] - t['lost']:+d} |"
        )
    lines.extend(
        [
            "",
            "## 运行与复核",
            "",
            (
                "本地使用宇树 G1、灵心 O6、Sparse5 和连续手指控制。"
                "Qwen3-VL-8B-Instruct 从开局到各次复核都实时推理，使用冻结技能库。"
                "策略接收指令、左目 RGB、相机标定、本体编码器和 IMU。没有提供场景编号、物体真值、深度或判分反馈。"
                "录像中外部视角和判分叠字均在执行后添加。右侧展示最近一次机载左目采样。"
            ),
            "",
            (
                "调用上游 warmup、run_loop、任务判据和 metrics.build_summary，长程任务使用 "
                "ordered_prompt_subtasks_v1 和上游 progress_summary。物理频率 2 kHz，控制频率 50 Hz。"
                "预热 0.4 秒，扫描包含在时限内，阻塞式推理不消耗仿真时间。每个起点只执行一次，没有跨次拼接。"
            ),
            "",
            (
                f"共 {overall['infrastructure_errors']} 个基础设施错误。复核了 {verifies['requests']:,} 次模型请求、"
                f"{verifies['ticks']:,} 个控制周期和 {verifies['states']:,} 个归档状态。"
                "用当时的传感器记录及原始回答重建动作，逐周期一致。原始状态经上游判题器回放，"
                f"判停和判分一致。全部 {verifies['episodes']} 个视频已逐帧解码，共 {verifies['frames']:,} 帧。"
            ),
            "",
            (
                f"[场景核查](world_check.json)逐一比较了 {report['world']['episodes']} 个起点与原场景文件。"
                "机器人以外的物体动力学参数、碰撞几何、关节和初始位姿均通过核查。"
            ),
            "",
            (
                f"对照两轮的初始状态、环境、相机标定、观测记录和三帧开局 RGB，"
                f"{report['matched_inputs']}/720 组的归档指纹完全一致。"
                "训练使用官方示范，含同指令检索。此前做过同一评测集，五个早期开发起点也保留在统计中。"
                "本轮是本地改装本体的重复测试，未提交榜单，不能当作未见任务的盲测。"
            ),
            "",
            (
                f"控制器版本为 `{report['policy_revision']}`，上游版本为 `{report['official_revision']}`。"
                "见[冻结清单](manifest.json)、[逐场封存](sealed.json)和[结构化报告](report.json)。"
            ),
        ]
    )
    (root / "report.md").write_text("\n".join(lines) + "\n")


def main():
    with patch.object(rua, "sources", sources):
        schedule = rua.locked(RUN)
        summary = rua.summarize(RUN)
    require_valid(summary, 720)
    prev = read(rua.RUN / "summary.json")
    require_valid(prev, 720)
    meta = read(RUN / "manifest.json")
    reviews = read(RUN / "reviews.json")
    world = read(RUN / "world_check.json")
    previous_check = read(rua.RUN / "replay_check.json")
    if not (
        world["episodes"] == 720
        and world["all_matched"]
        and [r["id"] for r in world["cases"]] == [r["id"] for r in schedule]
        and reviews["summary"] == checksum(RUN / "summary.json")
        and reviews["seal"] == checksum(RUN / "sealed.json")
        and reviews["episodes"] == len(reviews["checked"]) == 720
        and reviews["states"] == reviews["ticks"] + 720
        and meta["reference_manifest"] == checksum(rua.RUN / "manifest.json")
        and schedule == read(rua.RUN / "schedule.json")
        and previous_check["all_matched"]
        and previous_check["summary"] == checksum(rua.RUN / "summary.json")
        and previous_check["seal"] == checksum(rua.RUN / "sealed.json")
    ):
        raise ValueError("unverified report source")
    current, prior = summary["episodes"], prev["episodes"]
    tasks, cats = breakdown(current, RUN)
    for row in [*tasks, *cats]:
        prefix = row.get("task") or row["category"]
        row.update(compare(subset(current, prefix), subset(prior, prefix)))
    report = {
        "overall": metric_fields(summary),
        "failure_reasons": Counter(r["reason"] for r in current if r["status"] == "fail"),
        "categories": cats,
        "tasks": tasks,
        **paired_scores(current, prior),
        "official_revision": meta["official_revision"],
        "policy_revision": meta["policy_revision"],
        "prior_summary_sha256": previous_check["summary"],
        "matched_inputs": initial_pairs(schedule),
        "world": {k: v for k, v in world.items() if k != "cases"},
        "verification": {k: v for k, v in reviews.items() if k != "checked"},
    }
    scenes = write_tables(RUN, schedule, current, prior, reviews, report)
    report["partial_timing"] = partial_timing(RUN, scenes)
    if len(report["partial_timing"]) != report["long_horizon"]["partial"]:
        raise ValueError("partial trial count differs")
    video_index(RUN, scenes, tasks)
    batch.atomic(RUN / "report.json", report)
    markdown(RUN, report, scenes)
    print("Long horizon", report["long_horizon"], flush=True)


if __name__ == "__main__":
    main()
