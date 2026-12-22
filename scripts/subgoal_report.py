"""Offline matched analysis. A report requires the entire frozen schedule, action audits and videos."""

import argparse
import csv
import itertools
import json
from collections import Counter
from hashlib import sha256
from statistics import mean, median

import numpy as np

from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read
from s2b.rua.labels import title

STORE = ROOT / "results/subgoal"
MODES = ("v2", "geometry", "agent")
GROUPS = {"long": "长序列", "control": "无扰动取放", "stress": "外力扰动取放", "all": "混合总计"}
NAMES = {"v2": "V2", "geometry": "固定反馈", "agent": "8B 重规划"}
BLOCKED = {
    "archive",
    "camera_sha256",
    "criteria",
    "checker",
    "contacts",
    "depth",
    "object_id",
    "offset_m",
    "qpos",
    "qvel",
    "reset",
    "reward",
    "scene",
    "score",
    "status",
    "task_id",
    "xml_sha256",
}


def check_observation(value):
    if isinstance(value, dict):
        if set(value) & BLOCKED:
            raise ValueError("forbidden observation field")
        for item in value.values():
            check_observation(item)
    elif isinstance(value, list):
        for item in value:
            check_observation(item)


def digest(meta):
    return sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


def manifests(dest):
    plans = {m: read(dest / f"{m}.json") for m in MODES}
    rows = plans["v2"]["jobs"]
    if len(rows) != 48 or len({r["case"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicated schedule")
    for mode, plan in plans.items():
        if plan["mode"] != mode or plan["jobs"] != rows:
            raise ValueError("unpaired manifest")
        for name, key in plans["v2"]["sources"].items():
            if plan["sources"].get(name) != key:
                raise ValueError(f"changed shared source {name}")
    if plans["agent"]["sources"] != plans["geometry"]["sources"]:
        raise ValueError("ablation source mismatch")
    return rows, {m: digest(plan) for m, plan in plans.items()}


def inspect_trial(folder, mode, row, lock):
    if read(folder / "run_lock.json") != {"row": row, "hash": lock}:
        raise ValueError(f"trial does not match manifest {folder}")
    result = read(folder / "result.json")
    cond = read(folder / "condition.json")
    replay = read(folder / "replay.json")
    proof = read(folder / "verify.json")
    report = read(folder / "complete.json")
    chk = result["criteria"]
    n = result["control_steps"]
    if not (
        result["task"] == row["task"]
        and result["scene"] == f"demo_{row['id']:06d}"
        and cond["mode"] == result["mode"] == mode
        and cond["split"] == "validation"
        and cond["training_only"]
        and result["training"]
        and cond["offset_m"] == row["offset"]
        and result["status"] == report["status"]
        and result["status"] in ("success", "fail")
        and result["completed_atomic_steps"] == chk["completed_atomic_steps"] == report["completed"]
        and result["total_atomic_steps"] == chk["total_atomic_steps"] == report["total"]
        and result["score"] == chk["normalized_score"]
        and result["mujoco_version"] == "3.2.0"
        and result["physics_steps"] == 40 * n
        and 0 < n <= round(result["seconds"] * 50)
        and replay["steps"] == n
        and replay["exact"]
        and proof["opening_replayed"]
        and proof["views"] == 3
        and proof["record"] == checksum(folder / "complete.json")
        and proof["scoring"]["matched"]
        and proof["scoring"]["states"] == n + 1
        and proof["scoring"]["source"]
        == checksum(folder / "result.json")
        == report["hashes"]["result.json"]
        and (folder / "review.mp4").stat().st_size > 0
    ):
        raise ValueError(f"inconsistent trial {folder}")
    hashes = report["hashes"]
    init = {
        k: h
        for k, h in hashes.items()
        if k.startswith("input/rgb_")
        or k in ("input/calibration.json", "input/observation.json", "environment.json")
    }
    if len(init) != 6:
        raise ValueError("missing opening views")
    trace = read(folder / "plan/agent/timeline.json") if mode != "v2" else []
    if len(trace) != replay["reviews_including_start"]:
        raise ValueError("review count mismatch")
    if trace and (
        trace[0]["tick"] != 0
        or trace[-1]["tick"] >= n
        or any(b["tick"] <= a["tick"] for a, b in itertools.pairwise(trace))
    ):
        raise ValueError("stale review")
    replies = [k for k in hashes if k.startswith("plan/") and k.endswith("/response.json")]
    extra = sum(k.startswith("plan/agent/") for k in replies)
    interactive = mode in ("agent", "repair")
    if (interactive and extra < len(trace)) or (not interactive and extra):
        raise ValueError("wrong language model call count")
    if proof["opening_calls"] != len(replies) - extra or proof["later_calls"] != extra:
        raise ValueError("mismatched opening or review count")
    model_seconds = 0.0
    for name in replies:
        path = folder / name
        req = read(path.with_name("request.json"))
        check_observation(req["observation"])
        response = read(path)
        timing = response["timings"]
        model_seconds += (timing["prompt_ms"] + timing["predicted_ms"]) / 1000
        if response["choices"][0]["message"]["content"] != path.with_name("raw.txt").read_text():
            raise ValueError("raw model response mismatch")
    reviews = trace[1:] if interactive else []
    ok = result["status"] == "success"
    with np.load(folder / "local.npz", allow_pickle=False) as raw:
        a = sha256(raw["body"].tobytes() + raw["hands"].tobytes()).hexdigest()
        prefix = sha256()
        for field in ("body", "hands"):
            prefix.update(raw[field][: report["scan"]].tobytes())
    return {
        "case": row["case"],
        "suite": row["suite"],
        "task": row["task"],
        "group": row["suite"] if row["suite"] in ("control", "long") else "stress",
        "mode": mode,
        "success": int(ok),
        "reason": result["reason"],
        "completed": report["completed"],
        "total": report["total"],
        "score": result["score"],
        "simulation_s": result["sim_seconds"],
        "steps": n,
        "camera_checks": replay["looks"],
        "wall_s": report["elapsed_s"],
        "model_s": round(model_seconds, 3),
        "opening_calls": len(replies) - extra,
        "calls": len(replies),
        "agent_decisions": len(reviews) + int(interactive),
        "reviews": len(reviews),
        "branch_reviews": sum(len(e["choices"]) > 1 for e in reviews),
        "reground_calls": extra - len(trace) if interactive else 0,
        "invalid": sum(bool(e["invalid"]) for e in trace),
        "rejected": sum(e["answer"]["action"] != e["executed"] for e in trace),
        "review_wall_s": [e["wall_s"] for e in reviews],
        "verdicts": [e["answer"]["verdict"] for e in reviews],
        "achieved_empty_lift": sum(
            e["answer"]["verdict"] == "achieved"
            and e["evidence"].get("resistance") == "empty"
            and "withdraw" in e["choices"]
            for e in reviews
        ),
        "finish_achieved_on_failure": int(
            not ok
            and any(e["executed"] == "finish" and e["answer"]["verdict"] == "achieved" for e in reviews)
        ),
        "finish_failed_on_success": int(
            ok and any(e["executed"] == "finish" and e["answer"]["verdict"] == "failed" for e in reviews)
        ),
        "candidate": result["program"],
        "first_program": trace[0]["detail"]["program"] if trace else result["program"],
        "events": [e["executed"] for e in trace],
        "chained": sum("leg" in e["detail"] for e in trace),
        "rescans": sum(e["executed"] == "rescan" for e in trace),
        "next_skill_refusals": [
            e["detail"].get("rejected", "planner_chose_hold")
            for e in trace
            if e["executed"] == "hold" and "local_pick" in e["choices"]
        ],
        "initial": digest(init),
        "scan_actions": prefix.hexdigest(),
        "all_actions": a,
        "initial_decision": hashes["plan/decision.json"],
        "opening_responses": digest(
            {k: h for k, h in hashes.items() if k.endswith("/raw.txt") and not k.startswith("plan/agent/")}
        ),
        "video": f"{row['case']}_{mode}/review.mp4",
    }


def pair(cases, left, right):
    """Count improvements and regressions separately. Ties include double failures."""
    a = [r[left] for r in cases]
    b = [r[right] for r in cases]

    def difference(field):
        larger, smaller, same = [], [], []
        for x, y in zip(a, b, strict=True):
            d = x[field] - y[field]
            (larger if d > 0 else smaller if d < 0 else same).append(x["case"])
        return {"wins": larger, "losses": smaller, "ties": same}

    return {
        "success": difference("success"),
        "progress": difference("score"),
        "equal_actions": sum(x["all_actions"] == y["all_actions"] for x, y in zip(a, b, strict=True)),
        "equal_decisions": sum(
            x["initial_decision"] == y["initial_decision"] for x, y in zip(a, b, strict=True)
        ),
        "equal_replies": sum(
            x["opening_responses"] == y["opening_responses"] for x, y in zip(a, b, strict=True)
        ),
    }


def summarize(cases):
    out = {"n": len(cases)}
    for m in MODES:
        runs = [r[m] for r in cases]
        latencies = [t for r in runs for t in r["review_wall_s"]]
        out[m] = {
            **{
                k: sum(t[k] for t in runs)
                for k in (
                    "success",
                    "completed",
                    "total",
                    "steps",
                    "calls",
                    "opening_calls",
                    "reviews",
                    "agent_decisions",
                    "reground_calls",
                    "branch_reviews",
                    "chained",
                    "invalid",
                    "rejected",
                    "achieved_empty_lift",
                    "finish_achieved_on_failure",
                    "finish_failed_on_success",
                )
            },
            "mean_score": mean(r["score"] for r in runs),
            "mean_model_s": mean(r["model_s"] for r in runs),
            "mean_wall_s": mean(r["wall_s"] for r in runs),
            "median_review_s": median(latencies) if latencies else None,
            "p95_review_s": float(np.quantile(latencies, 0.95)) if latencies else None,
            "verdicts": Counter(x for r in runs for x in r["verdicts"]),
            "actions": Counter(x for r in runs for x in r["events"]),
            "chained_runs": sum(r["chained"] > 0 for r in runs),
            "rescans": sum(r["rescans"] for r in runs),
            "rescan_runs": sum(r["rescans"] > 0 for r in runs),
            "next_skill_refusals": Counter(reason for r in runs for reason in r["next_skill_refusals"]),
            "has_reaim": sum("reaim" in r["events"] for r in runs),
            "success_after_reaim": sum(r["success"] for r in runs if "reaim" in r["events"]),
        }
    for a, b in (("agent", "v2"), ("agent", "geometry"), ("geometry", "v2")):
        out[a + "_vs_" + b] = pair(cases, a, b)
    return out


def compare(cases):
    for case in cases:
        for k in ("case", "task", "group", "suite", "total", "initial", "scan_actions"):
            if len({case[m][k] for m in MODES}) != 1:
                raise ValueError(f"{case['v2']['case']} unpaired {k}")
    groups = {
        key: summarize([c for c in cases if key == "all" or c["v2"]["group"] == key]) for key in GROUPS
    }
    tasks = {
        name: summarize([c for c in cases if c["v2"]["task"] == name and c["v2"]["group"] != "stress"])
        for name in sorted({c["v2"]["task"] for c in cases})
    }
    stress = {
        name: summarize([c for c in cases if c["v2"]["suite"] == name])
        for name in sorted({c["v2"]["suite"] for c in cases if c["v2"]["group"] == "stress"})
    }
    return {
        "groups": groups,
        "natural_tasks": tasks,
        "stress_by_direction": stress,
        "three_way_equal_opening_decisions": sum(
            len({c[m]["initial_decision"] for m in MODES}) == 1 for c in cases
        ),
        "three_way_equal_opening_replies": sum(
            len({c[m]["opening_responses"] for m in MODES}) == 1 for c in cases
        ),
    }


def counts(result):
    return " / ".join(str(len(result[k])) for k in ("wins", "losses", "ties"))


def table(label, blocks, metric):
    lines = [
        f"## {label}",
        "",
        "| 条件 | 场数 | V2 | 固定反馈 | 8B 重规划 | 重规划对 V2 胜 / 负 / 平 | 重规划对固定反馈 胜 / 负 / 平 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in blocks:
        a, b = (counts(group["agent_vs_" + k][metric]) for k in ("v2", "geometry"))
        values = [
            str(group[m]["success"]) if metric == "success" else f"{group[m]['mean_score']:.1%}"
            for m in MODES
        ]
        lines.append("| " + " | ".join([name, str(group["n"]), *values, a, b]) + " |")
    return lines + [""]


def markdown(report, cases):
    g = report["groups"]
    total = g["all"]
    agent = total["agent"]
    lines = [
        "# 子目标重规划配对验证",
        "",
        (
            "三种策略使用同一批训练场景。每组 30 个自然起点，另对其中 3 个起点各施加 6 种方向的短时外力。"
            "混合总计描述这批条件，不能外推为完整 LocoMan 评测。"
        ),
        "",
        "整场通过只认上游循环的 success。进度是逐场 normalized_score 的均值。胜负按同条件逐对比较，平局含双方均失败。",
        "",
    ]
    blocks = [(GROUPS[k], group) for k, group in g.items()]
    lines += table("整场通过数", blocks, "success")
    lines += table("平均进度", blocks, "progress")
    tasks = [(title(name), data) for name, data in report["natural_tasks"].items()]
    lines += table("自然场景通过数", tasks, "success")
    lines += table("自然场景进度", tasks, "progress")
    lines += table("外力扰动通过数", report["stress_by_direction"].items(), "success")
    lines += [
        "## 决策与延迟",
        "",
        "| 策略 | 调用总数 | 原开局调用 | 分解 | 执行中复核 | 有多种选择的复核 | 再定位调用 | 每场模型耗时均值 | 每场实际耗时均值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODES:
        r = total[m]
        lines.append(
            f"| {NAMES[m]} | {r['calls']} | {r['opening_calls']} | {r['agent_decisions'] - r['reviews']} | "
            f"{r['reviews']} | {r['branch_reviews']} | {r['reground_calls']} | {r['mean_model_s']:.2f} s | {r['mean_wall_s']:.2f} s |"
        )
    lines += [
        "",
        (
            f"复核单次等待中位数 {agent['median_review_s']:.2f} s，P95 为 {agent['p95_review_s']:.2f} s。模型耗时按服务器的提示处理和解码计，"
            "实际耗时还包括物理、渲染、通信和记录。控制同步等待推理，50 Hz 为仿真时钟。"
        ),
        "",
        (
            f"执行中共复核 {agent['reviews']} 次，其中 {agent['branch_reviews']} 次有多个选择。"
            f"有 {agent['rescan_runs']} 场触发退回重扫，共重扫 {agent['rescans']} 次。"
            f"有 {agent['chained_runs']} 场在重扫后成功编译并接入后续技能，共接入 {agent['chained']} 段。"
            f"共有 {agent['invalid']} 次输出未通过格式校验，{agent['rejected']} 次提案与执行不同。"
        ),
        "",
        (
            f"抬起节点中有 {agent['achieved_empty_lift']} 次手指空握且模型报 achieved。"
            f"在选择 finish 时，{agent['finish_achieved_on_failure']} 场模型报 achieved 但最终失败，"
            f"{agent['finish_failed_on_success']} 场模型报 failed 但最终通过。"
            "模型回答的是当前检查点，终局判定可能更晚或另有要求，这些分歧不能直接换算成视觉准确率。"
        ),
        "",
        "## 一致性",
        "",
        (
            f"48 组三方起始场景、标定、三张 RGB、相机估计和扫描控制一致。"
            f"{report['three_way_equal_opening_replies']} 组三方原开局原始文本逐字相同，"
            f"{report['three_way_equal_opening_decisions']} 组开局候选 decision.json 相同。"
            f"重规划与固定反馈的完整动作序列有 {total['agent_vs_geometry']['equal_actions']} 组相同。"
            "对全部场次已用机载记录和缓存回答复算开局候选和控制指令，并将独立的物理存档交给上游逐步复核判停及得分。没有重新采样模型。"
        ),
        "",
        "## 每场录像与决策",
        "",
        "每格显示判定及已完成原子步骤。按目录查看同场的 result.json 和 plan/agent/timeline.json。",
        "",
        "| 条件 | 任务 | V2 | 固定反馈 | 8B 重规划 | 8B 执行动作 |",
        "|---|---|---|---|---|---|",
    ]
    for case in cases:
        a = case["agent"]
        row = [a["case"], title(a["task"])]
        for m in MODES:
            c = case[m]
            state = "通过" if c["success"] else "失败"
            row.append(f"[{state} {c['completed']}/{c['total']}]({c['video']})")
        row.append(f"[{' → '.join(a['events'])}]({a['case']}_agent/plan/agent/timeline.json)")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def report_for(dest):
    rows, locks = manifests(dest)
    expected = {dest / (r["case"] + "_" + m) for r in rows for m in MODES}
    if {p.parent for p in dest.glob("*/*/condition.json")} != expected:
        raise ValueError("missing or extra runs")
    cases = [{m: inspect_trial(dest / (r["case"] + "_" + m), m, r, locks[m]) for m in MODES} for r in rows]
    result = dict(locks=locks, **compare(cases))
    save(dest / "summary.json", result)
    with (dest / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]["v2"]))
        writer.writeheader()
        for case in cases:
            for row in case.values():
                writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    (dest / "REPORT.md").write_text(markdown(result, cases))
    for name, g in result["groups"].items():
        print(name, g["n"], {m: (g[m]["success"], round(g[m]["mean_score"], 4)) for m in MODES})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", default="paired", nargs="?")
    path = (STORE / p.parse_args().group).resolve()
    if not path.is_relative_to(STORE.resolve()):
        p.error("invalid group")
    report_for(path)
