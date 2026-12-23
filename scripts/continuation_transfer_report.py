"""Verify predeclared training reset by demonstration comparisons and publish every result."""

import argparse
import csv

from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from scripts.continuation_report import paired_opening, require
from scripts.continuation_transfer import directory
from scripts.run_continuation import child


def validate_matrix(manifest, status, reviews):
    pairs = [tuple(x) for x in manifest["pairs"]]
    demos = sorted(int(s) for s in manifest["choices"])
    require(manifest["training_only"] and not manifest["model_requests"], "unexpected execution mode")
    require(len(demos) >= 2 and pairs == [(i, j) for i in demos for j in demos], "incomplete matrix")
    expected = {f"{i}_{j}" for i, j in pairs}
    for batch in (status, reviews):
        require(set(batch["completed"]) == expected and not batch["errors"], "incomplete run or review")
    return pairs, demos


def counts(rows):
    return {
        "trials": len(rows),
        "first": sum(r["steps"] >= 1 for r in rows),
        "success": sum(r["success"] for r in rows),
    }


def summarize(rows, demos):
    return {
        "all": counts(rows),
        "source_start": counts([r for r in rows if r["reset"] == r["demo"]]),
        "other_start": counts([r for r in rows if r["reset"] != r["demo"]]),
        "by_source": {k: counts([r for r in rows if r["demo"] == k]) for k in demos},
        "by_start": {k: counts([r for r in rows if r["reset"] == k]) for k in demos},
    }


def markdown(rows, demos, stats):
    cells = {(r["reset"], r["demo"]): r for r in rows}
    lines = [
        "# 示范轨迹迁移实验",
        "",
        "每列是一条经跟踪修正、重定向到 G1 + O6 的示范。每行是同一指令下的一个官方训练起点。每格只有一次连续执行，点击步骤数可看录像。粗体表示回到示范的原起点。",
        "",
        "固定分段参考、视觉锚点纠偏和 Sparse5。新检查点只多采图，不改动作。本实验不调用 8B，不做失败重规划，也不从多次试验里选最优结果。使用原同步判据，数据来自训练集，不能作为正式成绩。",
        "",
        "|起点 ／ 示范|" + "|".join(str(k) for k in demos) + "|",
        "|---|" + "---:|" * len(demos),
    ]
    for i in demos:
        refs = []
        for j in demos:
            r = cells[i, j]
            link = f"[{r['steps']}/{r['total']}]({r['video']})"
            refs.append(f"**{link}**" if i == j else link)
        lines.append("|" + str(i) + "|" + "|".join(refs) + "|")
    lines += ["", "|分组|组合数|至少完成一步|整场完成|", "|---|---:|---:|---:|"]
    for label, key in (("原起点", "source_start"), ("其他起点", "other_start"), ("总计", "all")):
        item = stats[key]
        lines.append(f"|{label}|{item['trials']}|{item['first']}|{item['success']}|")
    lines += [
        "",
        "[逐场时间和结束原因](trials.csv) · [按示范和起点汇总](summary.json) · [实验清单](manifest.json) · [控制与评分复核](reviews.json)",
    ]
    return "\n".join(lines) + "\n"


def run(root):
    manifest, status, reviews = (read(root / f"{key}.json") for key in ("manifest", "status", "reviews"))
    pairs, demos = validate_matrix(manifest, status, reviews)
    require(checksum(root / "continuation_transfer.py") == manifest["source"], "source snapshot")
    records = []
    packets = {}
    for i, j in pairs:
        f = directory(root, i, j)
        key = f"{i}_{j}"
        proof = reviews["completed"][key]
        require(
            proof == read(f / "verify.json")
            and proof["score"]["matched"]
            and proof["control"]["exact"]
            and proof["views"] == 3
            and proof["seal"] == status["completed"][key] == checksum(f / "complete.json")
            and proof["video"] == checksum(f / "review.mp4")
            and proof["score"]["source"] == checksum(f / "result.json"),
            f"unverified replay {key}",
        )
        hashes = read(f / "complete.json")["hashes"]
        paired_opening(packets.setdefault(i, hashes), hashes)
        decision = manifest["choices"][str(j)]
        require(
            read(f / "plan/decision.json") == decision
            and checksum(f / "plan/decision.json") == hashes["plan/decision.json"],
            f"different program {key}",
        )
        result = read(f / "result.json")
        require(
            result["scene"] == f"demo_{i:06d}"
            and result["valid_trial"]
            and result["status"] in ("success", "fail")
            and result["control_steps"] == proof["control"]["ticks"],
            f"wrong trial {key}",
        )
        completed = result["completed_atomic_steps"]
        stages = result["criteria"].get("step_results", [])
        first = stages[0].get("elapsed") if stages and stages[0].get("completed") else None
        records.append(
            {
                "reset": i,
                "demo": j,
                "steps": completed,
                "total": result["total_atomic_steps"],
                "first_step_s": first,
                "success": int(result["status"] == "success"),
                "seconds": result["sim_seconds"],
                "reason": result["reason"],
                "video": str((f / "review.mp4").relative_to(root)),
                "video_sha256": proof["video"],
            }
        )
    summary = summarize(records, demos)
    with (root / "trials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    save(root / "summary.json", summary)
    (root / "README.md").write_text(markdown(records, demos, summary))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    run(child(parser.parse_args().name))
