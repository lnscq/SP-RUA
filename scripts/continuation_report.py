"""Audit a paired training comparison and publish episode-level video links and counts."""

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua.labels import category, key, title
from scripts.continuation_compare import same_prefix
from scripts.continuation_review import check_sources
from scripts.run_continuation import child


def require(condition, context):
    if not condition:
        raise ValueError(f"unverified comparison: {context}")


def norm(row):
    return {**row, "start_delta": row.get("start_delta", [0.0] * 3)}


def validate_batch(manifest, status, reviews, summary):
    rows = {r["id"]: norm(r) for r in manifest["rows"]}
    count = len(rows)
    require(
        count and count == len(manifest["rows"]) and manifest["training_only"],
        "non-training or duplicate resets",
    )
    require(len({r["split"] for r in rows.values()}) == 1, "mixed splits")
    require(count == status["planned"] == status["completed"] and not status["errors"], "missing trials")
    require({str(i) for i in rows} == set(status["episodes"]), "trial index")
    require({f"{i:06d}" for i in rows} == set(reviews["checked"]) and not reviews["errors"], "replay index")
    require(
        summary["batch_complete"]
        and summary["planned"] == summary["valid_trials"] == count
        and not summary["infrastructure_errors"],
        "invalid trial",
    )
    totals = Counter(r["status"] for r in status["episodes"].values())
    require(
        totals == status["counts"]
        and set(totals) <= {"success", "fail"}
        and totals["success"] == summary["successes"],
        "status totals",
    )
    return rows


class Batch:
    def __init__(self, name):
        self.name = name
        self.path = child(name)
        self.manifest = read(self.path / "manifest.json")
        self.status = read(self.path / "status.json")
        self.reviews = read(self.path / "reviews.json")
        summary = read(self.path / "training_summary.json")
        self.rows = validate_batch(self.manifest, self.status, self.reviews, summary)
        self.summary = {int(r["scene"].split("_")[-1]): r for r in summary["episodes"]}
        require(set(self.rows) == set(self.summary), "summary resets")
        check_sources(self.path, self.manifest)
        self.variant = self.manifest["variant"]

    def episode(self, i):
        tag = f"{i:06d}"
        folder = self.path / tag
        entry = self.status["episodes"][str(i)]
        meta = read(folder / "complete.json")
        files = meta["hashes"]
        check = read(folder / "verify.json")
        result = read(folder / "result.json")
        cond = read(folder / "condition.json")
        row = self.rows[i]
        require(check == self.reviews["checked"][tag], f"{tag} review")
        require(
            meta["training"]
            and cond["training_only"]
            and cond["mode"] == self.variant
            and cond["split"] == row["split"]
            and cond["offset_m"] == row["offset"]
            and cond.get("start_delta", [0.0] * 3) == row["start_delta"],
            f"{tag} condition",
        )
        require(entry["seal"] == checksum(folder / "complete.json") == check["record"], f"{tag} seal")
        require(
            check["score"]["matched"]
            and check["score"]["episode"] == tag
            and check["views"] == 3
            and check["control"]["identical"]
            and check["control"]["steps"] == result["control_steps"]
            and check["video"] == checksum(folder / "review.mp4"),
            f"{tag} replay or video",
        )
        require(
            result["task"] == row["task"]
            and result["scene"] == f"demo_{tag}"
            and result["valid_trial"]
            and result["status"] == entry["status"]
            and result["completed_atomic_steps"] == entry["atomic"]
            and result["total_atomic_steps"] == entry["total"]
            and result["control_steps"] == entry["steps"]
            and result == self.summary[i],
            f"{tag} outcome",
        )
        for name, digest in files.items():
            require(checksum(folder / name) == digest, f"{tag} {name}")
        requests = read(folder / "requests.json")
        asked = requests["shared"] + requests["live"]
        stored = {str(Path(p).parent) for p in files if p.endswith("/request.json")}
        require(
            set(asked) == stored
            and len(asked) == len(stored) == check["control"]["requests"]
            and entry["shared"] == len(requests["shared"])
            and entry["live"] == len(requests["live"]),
            f"{tag} VLM requests",
        )
        return folder, entry, files, requests, check


def paired_opening(a, b):
    keys = {
        k
        for k in a
        if k.startswith("input/rgb_")
        or k in {"input/observation.json", "input/calibration.json", "environment.json"}
    }
    require(len(keys) == 6 and all(a[k] == b.get(k) for k in keys), "opening packet")


def episode(old, new, i, dest):
    a, ra, fa, qa, va = old.episode(i)
    b, rb, fb, qb, vb = new.episode(i)
    paired_opening(fa, fb)
    require(read(b / "condition.json")["source"] == str(Path(old.name) / a.name), f"{i} reference folder")
    require(
        "plan/baseline" in qb["shared"]
        and (qa["shared"] + qa["live"])[: len(qb["shared"])] == qb["shared"],
        f"{i} request prefix",
    )
    for folder in qb["shared"]:
        for name in (
            "request.json",
            "response.json",
            "raw.txt",
            read(b / folder / "request.json")["image"],
        ):
            f = folder + "/" + name
            require(fa[f] == fb[f], f"{i} shared request {f}")
    require(ra["total"] == rb["total"], f"{i} atomic denominator")
    cut = same_prefix(a, b)
    same = cut == ra["steps"] == rb["steps"]
    require(
        not same or (ra["status"], ra["atomic"]) == (rb["status"], rb["atomic"]),
        f"{i} equal commands, different score",
    )
    task = new.rows[i]["task"]
    changes = read(b / "changes.json")
    events = sorted(
        {r.get("event", "") for r in changes}
        - {
            "",
            "agent",
            "localize",
            "retention",
            "check_hold",
            "no_reach_back",
            "blocked",
            "plane_rejected",
            "stop",
            "anchor",
        }
    )
    earlier = read(a / "plan/agent/timeline.json")
    later = read(b / "plan/agent/timeline.json")
    actions = [r["executed"] for r in later]
    return {
        "reset": a.name,
        "task": task,
        "group": category(task),
        "title": title(task),
        "old": int(ra["status"] == "success"),
        "new": int(rb["status"] == "success"),
        "old_atomic": ra["atomic"],
        "new_atomic": rb["atomic"],
        "total_atomic": ra["total"],
        "old_steps": ra["steps"],
        "new_steps": rb["steps"],
        "identical_steps": cut,
        "same": int(same),
        "old_end": ra["reason"],
        "new_end": rb["reason"],
        "old_calls": ra["shared"] + ra["live"],
        "new_calls": rb["shared"] + rb["live"],
        "shared": rb["shared"],
        "live": rb["live"],
        "old_invalid": sum(bool(r["invalid"]) for r in earlier),
        "new_invalid": sum(bool(r["invalid"]) for r in later),
        "fallback_actions": " ".join(r["executed"] for r in later if r["invalid"]),
        "actions": " ".join(actions),
        "events": " ".join(events),
        "old_video": os.path.relpath(a / "review.mp4", dest),
        "new_video": os.path.relpath(b / "review.mp4", dest),
        "old_sha256": va["video"],
        "new_sha256": vb["video"],
        "old_seal": va["record"],
        "new_seal": vb["record"],
    }


def counts(rows):
    fields = (
        "old",
        "new",
        "old_atomic",
        "new_atomic",
        "total_atomic",
        "same",
        "old_calls",
        "new_calls",
        "shared",
        "live",
        "old_invalid",
        "new_invalid",
    )
    return {
        **{name: sum(r[name] for r in rows) for name in fields},
        "n": len(rows),
        "wins": [r["reset"] for r in rows if r["new"] > r["old"]],
        "losses": [r["reset"] for r in rows if r["new"] < r["old"]],
    }


def markdown(report, rows):
    total = report["total"]
    tag = {"train": "训练起点", "dev": "开发起点", "validation": "训练集内部留出起点"}[report["split"]]
    text = [
        f"# {report['old']} 与 {report['new']} 的同起点对照",
        "",
        f"{tag}，共 {total['n']} 对。使用 LocoMan 原同步评测器、原时钟和原终止条件。此处的场景来自训练数据，不能用作正式榜成绩。",
        "",
        "|类别|旧版成功|新版成功|新增|回退|",
        "|---|---:|---:|---:|---:|",
    ]
    for name, c in [*report["groups"].items(), ("合计", total)]:
        text.append(f"|{name}|{c['old']}/{c['n']}|{c['new']}/{c['n']}|{len(c['wins'])}|{len(c['losses'])}|")
    text.extend(
        [
            "",
            f"官方记录的原子步骤完成数从 {total['old_atomic']}/{total['total_atomic']} 变为 {total['new_atomic']}/{total['total_atomic']}。原子步骤只用于诊断，不折算为整场成功。",
            "",
            f"共有 {total['same']} 对的整段动作完全一致。Qwen 旧版有 {total['old_calls']} 次请求，新版有 {total['new_calls']} 次，其中同输入复用 {total['shared']} 次，重新推理 {total['live']} 次。每场只允许复用从开局起连续匹配的请求。",
            "",
            f"决策时间线记录的无效回答或请求异常，旧版 {total['old_invalid']} 次，新版 {total['new_invalid']} 次。这些回退动作不能视为模型自主选择。",
            "",
            "每个编号都链接到该场的完整录像。CSV 保存逐场动作、首次分叉前一致的控制周期数、结束原因、录像与记录的 SHA-256。",
            "",
            "|编号|任务|旧版|新版|旧版步骤|新版步骤|相同周期|",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        a, b = [f"[{('失败', '成功')[r[side]]}]({r[side + '_video']})" for side in ("old", "new")]
        text.append(
            f"|{r['reset']}|{key(r['task'])} {r['title']}|{a}|{b}|{r['old_atomic']}/{r['total_atomic']}|{r['new_atomic']}/{r['total_atomic']}|{r['identical_steps']}|"
        )
    return "\n".join(text) + "\n"


def run(a, b, workers):
    old, new = Batch(a), Batch(b)
    require(
        old.manifest["model"] == new.manifest["model"] and new.manifest["reference"] == a,
        "model or reference",
    )
    require(all(old.rows.get(i) == r for i, r in new.rows.items()), "unmatched conditions")
    dest = new.path / "paired_report"
    if dest.exists():
        raise FileExistsError(dest)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda i: episode(old, new, i, dest), sorted(new.rows)))
    report = {
        "old": a,
        "new": b,
        "split": next(iter(new.rows.values()))["split"],
        "matched_manifests": [checksum(batch.path / "manifest.json") for batch in [old, new]],
        "complete_reference": (old.rows == new.rows),
        "total": counts(rows),
        "groups": {
            group: counts([r for r in rows if r["group"] == group])
            for group in dict.fromkeys(r["group"] for r in rows)
        },
    }
    content = markdown(report, rows)
    dest.mkdir()
    with (dest / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (dest / "README.md").write_text(content)
    print(report["total"], dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.old, args.new, args.workers)
