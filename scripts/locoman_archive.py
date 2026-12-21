"""Make and verify a video for each distinct saved LocoMan simulation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess

from scripts.render_locoman import render, probe, TAGS
from s2b.agent import save
from s2b.locoman.live import DATA, sha
from s2b.locoman.audit import resolve
from s2b.model import ROOT

VIDEO = DATA / "videos"
LABELS = {
    "physics/fine": "人工标定 DSL · 3.2 细步长",
    "physics/implicit": "人工标定 DSL · 3.2 隐式积分",
    "physics/standard": "人工标定 DSL · 3.2 控制器设置",
    "calibration_pick": "人工标定 DSL · 抓取候选",
    "comparisons/base": "同一 Qwen 动作 · 后训练前",
    "comparisons/final": "同一 Qwen 动作 · 后训练 8000 步",
    "comparisons/scene_00": "冻结 Qwen 动作 · 跨场景",
    "comparisons/scene_01": "冻结 Qwen 动作 · 跨场景",
    "comparisons/scene_13": "冻结 Qwen 动作 · 跨场景",
    "library": "Qwen 编排标定动作",
    "guided": "Qwen 编排标定动作 · 人工接触提示",
}
TAGS.update(LABELS)


def paths(folder):
    parts = folder.relative_to(DATA).parts
    task = json.loads((folder / "result.json").read_text())["task"]
    group = parts[0]
    if group == "physics":
        group = "/".join(parts[:2])
    if group == "calibration_pick":
        return group, VIDEO / group / (parts[1] + ".mp4")
    if group == "comparisons":
        parent = Path(*parts[:-1])
        return str(parent), VIDEO / parent / (task + ".mp4")
    selected = resolve(DATA / group / task)
    if selected == folder:
        return group, VIDEO / group / (task + ".mp4")
    return group, VIDEO / "attempts" / group / task / (folder.name + ".mp4")


def records(groups):
    albums = {}
    for trace in sorted(DATA.rglob("rollout.npz")):
        folder = trace.parent
        if not (folder / "result.json").is_file() or not (folder / "plan.json").is_file():
            raise ValueError(folder)
        group, dest = paths(folder)
        if groups and not any(group == g or group.startswith(g + "/") for g in groups):
            continue
        follow = group == "guided" and (folder / "follow_through.npz").is_file()
        key = (group, sha(trace), follow)
        albums.setdefault(key, []).append((folder, dest, group, False, False, follow))
    # Keep one copy for bit-identical retries inside a group.
    return [
        sorted(entries, key=lambda e: ("attempts" in e[1].parts, str(e[1])))
        for entries in albums.values()
    ]


def check(arg):
    path, decode = arg
    rel = str(path.relative_to(ROOT))
    if not path.is_file():
        raise FileNotFoundError(rel)
    meta = probe(path)
    assert (
        meta["codec_name"] == "h264"
        and meta["pix_fmt"] == "yuv420p"
        and meta["avg_frame_rate"] == "25/1"
    )
    if decode:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "3",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
    return rel, dict(**meta, bytes=path.stat().st_size, sha256=sha(path), fully_decoded=decode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--render", action="store_true")
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    albums = records(opt.groups)
    jobs = [e[0] for e in albums]
    if opt.render:
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(render, jobs))
    if opt.verify:
        if opt.groups:
            raise ValueError("verify the whole archive together")
        table = {}
        for entries in albums:
            dst = entries[0][1]
            meta = json.loads(dst.with_suffix(".json").read_text())
            assert meta["video_sha256"] == sha(dst)
            for folder, *_ in entries:
                assert meta["rollout_sha256"] == sha(folder / "rollout.npz")
                table[str(folder.relative_to(ROOT))] = str(dst.relative_to(ROOT))
        files = sorted(VIDEO.rglob("*.mp4")) + sorted(ROOT.glob("G1_O6_LocoMan5*.mp4"))
        if not files or any("partial" in p.name for p in files):
            raise ValueError("no movies or incomplete archive")
        with ProcessPoolExecutor(opt.workers) as pool:
            media = dict(pool.map(check, [(path, True) for path in files]))
        save(VIDEO / "index.json", dict(mapping=table, media=media))
        print("Verified", len(table), "traces,", len(media), "movie files", flush=True)
    else:
        print(len(jobs), "unique recordings for", sum(map(len, albums)), "traces", flush=True)


if __name__ == "__main__":
    main()
