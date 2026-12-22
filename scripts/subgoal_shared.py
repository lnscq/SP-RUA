"""Post-hoc ablation. Drive both noninteractive policies from the agent's cached opening replies.

Repeat all conditions once, with fresh physics and the same live cameras. Only reuse answers when
the new image and the entire request match. No later agent request, action, score or pose is supplied.
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read
from scripts.subgoal_eval import sources
from scripts.subgoal_live import STORE, run
from scripts.subgoal_report import (
    GROUPS,
    MODES,
    compare,
    digest,
    inspect_trial,
    manifests,
    table,
)


def bind(src, dest):
    """Lock to every agent opening before any counterfactual control calls."""
    rows, locks = manifests(src)
    for m in MODES:
        if read(src / f"{m}.json")["sources"] != sources(m):
            raise ValueError(f"source change for {m}")
    records = {}
    for row in rows:
        folder = src / (row["case"] + "_agent")
        if read(folder / "run_lock.json") != {"row": row, "hash": locks["agent"]}:
            raise ValueError(f"invalid source {folder}")
        hashes = read(folder / "complete.json")["hashes"]
        records[row["case"]] = {
            path: key
            for path, key in hashes.items()
            if path.startswith(("plan/baseline/", "plan/semantic/"))
        }
    meta = {
        "source": str(src.relative_to(STORE)),
        "locks": locks,
        "openings": records,
        "code": checksum(ROOT / "scripts/subgoal_shared.py"),
        "jobs": rows,
        "modes": ["v2", "geometry"],
    }
    out = dest / "manifest.json"
    if out.exists():
        if meta != read(out):
            raise ValueError("changed replay definition")
    else:
        save(out, meta)
    return meta


def cached(source, target, hashes):
    used = set()

    def ask(prompt, observation, image_path, folder, seed=23, *, schema=None):
        path = folder.relative_to(target)
        if path in used or path.parts[0] not in ("baseline", "semantic"):
            raise RuntimeError(f"unexpected request {path}")
        expected = {
            "model": "local-vlm",
            "seed": seed,
            "max_tokens": 1500,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "system": prompt,
            "observation": observation,
            "image": image_path.name,
        }
        if schema is not None:
            expected["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        old = source / path
        for name in ("request.json", "response.json", "raw.txt", "image.png"):
            if checksum(old / name) != hashes[str(Path("plan") / path / name)]:
                raise RuntimeError(f"cached file changed {path}/{name}")
        if expected != read(old / "request.json") or checksum(image_path) != checksum(old / "image.png"):
            raise RuntimeError(f"opening request differs {path}")
        used.add(path)
        save(folder / "request.json", expected)
        for name in ("response.json", "raw.txt"):
            shutil.copyfile(old / name, folder / name)
        return json.loads((folder / "raw.txt").read_text())

    return ask, used


def counterfactual(job):
    src, dest, row, mode, hashes, key = job
    original = src / (row["case"] + "_agent")
    out = dest / (row["case"] + "_" + mode)
    lock = {"row": row, "hash": key}
    if out.exists():
        if (out / "complete.json").is_file() and read(out / "run_lock.json") == lock:
            return
        raise ValueError(f"invalid or partial run {out}")
    ask, used = cached(original / "plan", out / "plan", hashes)
    with patch("s2b.rua.client.ask", ask), patch("s2b.onboard.intent.ask", ask):
        run(row["id"], out, mode, row["offset"], 0)
    if len(used) != sum(p.endswith("/request.json") for p in hashes):
        raise ValueError("omitted opening call")
    if read(out / "plan/decision.json") != read(original / "plan/decision.json"):
        raise ValueError(f"different compiled opening {out}")
    save(out / "run_lock.json", lock)


def summarize(src, dest, meta):
    cases = []
    key = digest(meta)
    links = []
    for row in meta["jobs"]:
        case = {}
        for mode in MODES:
            root, lock = (src, meta["locks"]["agent"]) if mode == "agent" else (dest, key)
            folder = root / (row["case"] + "_" + mode)
            case[mode] = inspect_trial(folder, mode, row, lock)
        cases.append(case)
        videos = [
            f"[{case[m]['completed']}/{case[m]['total']}](../{src.name + '/' if m == 'agent' else dest.name + '/'}{case[m]['video']})"
            for m in MODES
        ]
        links.append("| " + " | ".join([row["case"], *videos]) + " |")
    result = compare(cases)
    if min(result["three_way_equal_opening_replies"], result["three_way_equal_opening_decisions"]) != len(
        cases
    ):
        raise ValueError("opening replay did not match")
    # Cached timings belong to the original opening. Do not compare them to live latencies.
    for group in ("groups", "natural_tasks", "stress_by_direction"):
        for stat in result[group].values():
            for mode in MODES:
                for k in ("mean_wall_s", "mean_model_s"):
                    stat[mode].pop(k)
    save(dest / "summary.json", {"lock": key, "cached": True, **result})
    blocks = [(GROUPS[k], group) for k, group in result["groups"].items()]
    lines = [
        "# 固定开局输出的补充对照",
        "",
        (
            "从实时重规划组提取开局阶段的原始回复。V2 和固定反馈各自从相同初态完整执行 48 次，"
            "只有开局请求和图像完全相同时才能使用缓存。没有复用 Agent 后续回答。"
            "重规划组沿用原记录。三组每个起点的开局文本和初始候选一致。"
            "该事后分析单列，不替换实时验证，不比较缓存耗时。"
        ),
        "",
    ]
    lines += table("整场通过数", blocks, "success")
    lines += table("逐场平均进度", blocks, "progress")
    lines += [
        "## 录像与已完成原子步骤",
        "",
        "| 条件 | 固定开局 V2 | 固定开局反馈 | 实时 Agent |",
        "|---|---|---|---|",
        *links,
    ]
    (dest / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:19]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "summary"])
    parser.add_argument("--source", default="paired")
    parser.add_argument("--dest", default="shared")
    parser.add_argument("--workers", type=int, default=8)
    opts = parser.parse_args()
    if not all(name.isidentifier() for name in (opts.source, opts.dest)) or opts.source == opts.dest:
        parser.error("use distinct group names")
    src, dest = STORE / opts.source, STORE / opts.dest
    if not all(p.resolve().is_relative_to(STORE.resolve()) for p in (src, dest)):
        parser.error("invalid location")
    meta = bind(src, dest)
    key = digest(meta)
    print("shared opening", key, flush=True)
    if opts.action == "run":
        jobs = [
            (src, dest, row, m, meta["openings"][row["case"]], key)
            for row in meta["jobs"]
            for m in meta["modes"]
        ]
        with ProcessPoolExecutor(opts.workers) as pool:
            list(pool.map(counterfactual, jobs))
    elif opts.action == "summary":
        summarize(src, dest, meta)


if __name__ == "__main__":
    main()
