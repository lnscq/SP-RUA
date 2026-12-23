"""Read a verified training pair, separating VLM requests, choices and executed skills."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from scripts.continuation_report import Batch, require


def decision_rows(reset, timeline, requests):
    shared, live = (set(requests[k]) for k in ("shared", "live"))
    require(not shared.intersection(live), "request both reused and live")
    previous = -1
    require(timeline and timeline[0]["tick"] == 0, "missing opening")
    rows = []
    for index, event in enumerate(timeline):
        tick = event["tick"]
        path = f"plan/agent/{index:02d}_{tick:04d}"
        require(path in shared | live, f"{reset} missing VLM request at {tick}")
        require(previous == event["previous_tick"] < tick, "out of order decision")
        previous = tick
        options = event["choices"]
        answer = event["answer"]
        require(len(set(options)) == len(options) and event["executed"] in options, "invalid menu")
        require(answer["action"] in options, "unavailable proposal")
        rows.append(
            {
                "reset": reset,
                "tick": tick,
                "image_time_s": f"{tick / 50:.2f}",
                "phase": "review" if index else "initial",
                "source": "shared" if path in shared else "live",
                "check": event["check"],
                "options": " ".join(options),
                "option_count": len(options),
                "invalid": event["invalid"] or "",
                "requested": "" if event["invalid"] else answer["action"],
                "executed": event["executed"],
                "verdict": answer.get("verdict", ""),
                "observation": answer.get("observation", ""),
                "model_goals": ""
                if event["invalid"]
                else json.dumps(answer["remaining"], ensure_ascii=False),
                "kept_goals": json.dumps(event["remaining"], ensure_ascii=False),
                "path": path,
            }
        )
    return rows


def check_answer(row, event, context, raw):
    # The one-image aperture check returns an opening label. Its remaining goals
    # come from the supervisor, so never attribute them to the model.
    state = context["state"]
    aperture = "opening" in context["schema"]["properties"]
    if aperture:
        require(
            "tick" not in state
            and state["check"] in ("receiving cavity is visibly open", "source still accessible"),
            "unexpected aperture check",
        )
        row["model_goals"] = ""
    else:
        require(state["tick"] == row["tick"], "decision clock")
    if not row["invalid"]:
        answer = event["answer"]
        if aperture:
            outcome = {"exposed": "achieved", "flush": "failed", "unclear": "uncertain"}
            require(
                raw["observation"] == answer["observation"]
                and raw["action"] == answer["action"]
                and outcome[raw["opening"]] == answer["verdict"],
                "aperture response",
            )
        else:
            require(raw == answer, "decision response")


def episode(batch, i):
    folder, entry, files, requests, _ = batch.episode(i)
    name = folder.name
    plan = read(folder / "plan/decision.json")
    timeline = read(folder / "plan/agent/timeline.json")
    rows = decision_rows(name, timeline, requests)
    for event, row in zip(timeline, rows, strict=True):
        path = row.pop("path")
        context = read(folder / path / "context.json")
        state = context["state"]
        require(
            files[path + "/camera.png"] == event["camera_sha256"] == context["image_sha256"]
            and state["check"] == event["check"]
            and state["evidence"] == event["evidence"]
            and list(state["choices"]) == event["choices"],
            f"{name} context at {row['tick']}",
        )
        check_answer(row, event, context, read(folder / path / "raw.txt") if not row["invalid"] else None)
        row.update(batch=batch.name, request_path=f"{batch.name}/{name}/{path}")
    single = sum(r["option_count"] == 1 for r in rows)
    meta = {
        "reset": name,
        "batch": batch.name,
        "task": batch.rows[i]["task"],
        "result": entry["status"],
        "prior": plan["prior_route"],
        "route": plan["route"],
        "program": plan["program"],
        "calls": entry["shared"] + entry["live"],
        "shared": entry["shared"],
        "live": entry["live"],
        "decisions": len(rows),
        "single": single,
        "multiple": len(rows) - single,
        "begin_only": int(rows[0]["options"] == "begin"),
        "invalid": sum(bool(r["invalid"]) for r in rows),
        "overridden": sum(not r["invalid"] and r["requested"] != r["executed"] for r in rows),
        "actions": " ".join(r["executed"] for r in rows),
    }
    return meta, rows


def aggregate(episodes):
    records = [item[0] for item in episodes]
    decisions = [r for _, rows in episodes for r in rows]
    return {
        "episodes": len(records),
        **{key: Counter(r[key] for r in records) for key in ("prior", "route", "program")},
        **{
            key: sum(r[key] for r in records)
            for key in (
                "calls",
                "shared",
                "live",
                "decisions",
                "single",
                "multiple",
                "begin_only",
                "invalid",
                "overridden",
            )
        },
        "episodes_with_choices": sum(r["multiple"] > 0 for r in records),
        "actions": Counter(r["executed"] for r in decisions),
        "multi_actions": Counter(r["executed"] for r in decisions if r["option_count"] > 1),
        "live_decisions": sum(r["source"] == "live" for r in decisions),
    }


def paired_stats(first, second, totals):
    require(len(first) == len(second) == totals["n"], "incomplete comparison")
    pairs = [(a[0], b[0]) for a, b in zip(first, second, strict=True)]
    require(all(a["reset"] == b["reset"] and a["task"] == b["task"] for a, b in pairs), "pair order")
    wins = [b for a, b in pairs if a["result"] == "fail" and b["result"] == "success"]
    losses = [b for a, b in pairs if a["result"] == "success" and b["result"] == "fail"]
    require([r["reset"] for r in wins] == totals["wins"], "win set")
    require([r["reset"] for r in losses] == totals["losses"], "loss set")
    return {
        "same_initial_route_and_program": sum(
            (a["route"], a["program"]) == (b["route"], b["program"]) for a, b in pairs
        ),
        "wins": len(wins),
        "losses": len(losses),
        "wins_without_new_requests": [r["reset"] for r in wins if not r["live"]],
        "wins_without_multiple_choices": [r["reset"] for r in wins if not r["multiple"]],
    }


def markdown(data):
    paired = data["pair"]
    lines = [
        "# 8B 接到多少次请求，有几次可以选择动作",
        "",
        "只统计已复核的同起点训练对照。请求包括语义解析和定位。子目标决策仅统计时间线上的调用。多选表示有至少两个动作可选，其中可能包含保持或等待。",
        "",
        "|批次|场数|请求|子目标决策|单选|多选|至少一次多选的场数|开局只有 begin|无效回答|有效提议与执行不同|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in data["runs"].items():
        lines.append(
            f"|{name}|{r['episodes']}|{r['calls']}|{r['decisions']}|{r['single']}|{r['multiple']}|"
            f"{r['episodes_with_choices']}|{r['begin_only']}|{r['invalid']}|{r['overridden']}|"
        )
    lines += [
        "",
        f"{paired['same_initial_route_and_program']} 对的开局路由和程序名称相同。后续仍可切换程序或调整参考。",
        "",
        (
            f"新版比旧版多通过 {paired['wins']} 场，另有 {paired['losses']} 场从成功变为失败。"
            f"新增成功里有 {len(paired['wins_without_new_requests'])} 场全程只复用相同输入的旧回复，"
            f"有 {len(paired['wins_without_multiple_choices'])} 场全程没有多选决策。这两项可以重叠。"
        ),
        "",
        "即便只有一个动作，8B 仍可输出目标和观察。动作选项个数不能量化模型贡献，因果归因需要独立消融。",
        "",
        "[逐场路由和动作](episodes.csv) · [每次决策及其输入目录](decisions.csv) · [分项计数](summary.json) · [逐场录像](../paired_report/README.md)",
        "",
        (
            "decisions.csv 的 request_path 相对 results/subgoal/continuation，可查 camera.png、context.json 和 raw.txt。"
            "第一个 tick 为首帧时间，实际在扫描结束时才问。model_goals 是模型输出，单图开口检查不请求目标列表。kept_goals 包含程序保留的未完成事项。"
            "无效回答时 requested 留空，executed 记录程序的回退动作。"
        ),
    ]
    return "\n".join(lines) + "\n"


def run(name, workers):
    new = Batch(name)
    dest = new.path / "agent_trace"
    if dest.exists():
        raise FileExistsError(dest)
    report = read(new.path / "paired_report/summary.json")
    require(new.name == report["new"] and new.manifest["reference"] == report["old"], "reference")
    old = Batch(report["old"])
    batches = (old, new)
    require(
        report["matched_manifests"] == [checksum(b.path / "manifest.json") for b in batches], "manifest"
    )
    require(all(old.rows.get(i) == r for i, r in new.rows.items()), "different training conditions")
    ids = sorted(new.rows)
    with ThreadPoolExecutor(workers) as pool:
        runs = {b.name: list(pool.map(lambda i, batch=b: episode(batch, i), ids)) for b in batches}
    totals = report["total"]
    summary = {
        "runs": {label: aggregate(rows) for label, rows in runs.items()},
        "pair": paired_stats(runs[old.name], runs[new.name], totals),
    }
    for which, batch in zip(("old", "new"), batches, strict=True):
        current = summary["runs"][batch.name]
        require(current["calls"] == totals[which + "_calls"], "request count")
        require(current["invalid"] == totals[which + "_invalid"], "invalid reply count")
    episodes = [e for records in runs.values() for e in records]
    dest.mkdir()
    for file, rows in (
        ("episodes.csv", [record for record, _ in episodes]),
        ("decisions.csv", [row for _, events in episodes for row in events]),
    ):
        with (dest / file).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (dest / "README.md").write_text(markdown(summary))
    print(summary["pair"], dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new", help="Run scripts.continuation_report on this pair first.")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.new, args.workers)
