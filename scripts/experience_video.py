"""Render and verify every training and validation run in the local V2 archive, including failures."""

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

LABELS = dict(
    scan="机载扫描",
    tracking="跟踪迭代",
    coupling="手指时序",
    reach="抓位搜索",
    baseline="原库对照",
    validation="独立验证",
    development="迁移练习",
    mechanism="机构操作",
    foot="脚部操作",
    hold="持物练习",
    access="接近练习",
    servo="视觉修正",
    transport="落放练习",
    bimanual="双手练习",
    transfer="跨站位",
    portable="共用抓取",
    guided="抓持复核",
    low="低位抓持",
    bearing="负载练习",
    feedback="接触反馈",
    landing="转身投放",
    uncage="松指练习",
    delayed="延后开掌",
    enclose="双手夹持",
    wide="双臂接触",
    release="平稳释放",
    steady="双手托举",
    convey="双手转运",
    pedal="踩踏练习",
    crouch="低位练习",
    candidate="试选技能",
    align="示范对齐",
    adapt="接触修正",
    object="位置变化",
    probe="动作探索",
)


def catalog(root, parts=None):
    for section in ("training", "validation"):
        base = root / section
        if not base.exists():
            continue
        for p in sorted(base.iterdir()):
            if parts and p.name not in parts and section not in parts:
                continue
            if not p.is_dir():
                continue
            for path in sorted(p.rglob("archive.npz")):
                src = path.parent
                if not (src / "environment.json").exists():
                    continue
                if not ((src / "experience.json").exists() or (src / "complete.json").exists()):
                    continue
                group = p.name if section == "training" else "validation"
                yield src, root / "videos" / src.relative_to(root).with_suffix(".mp4"), group


def init(cards):
    rank = multiprocessing.current_process()._identity[-1] - 1
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(cards[rank % len(cards)])
    from s2b.experience.resets import register
    from s2b.rua import backend
    from scripts import render_rua

    register()
    render_rua.ATTEMPTS.update(LABELS)
    # Repeated runs on one equipment setup can share the loaded immutable model.
    original = backend.world
    last = None
    w = None

    def load(spec):
        nonlocal last, w
        if spec != last:
            w = None
            w = original(spec)
            last = spec
        return w

    backend.world = load


def group(jobs):
    from scripts import render_rua

    for src, dst, mode in jobs:
        if mode not in render_rua.ATTEMPTS:
            render_rua.ATTEMPTS[mode] = "训练回放"
        render_rua.render((src, dst, mode))
    return len(jobs)


def main():
    from s2b.experience.resets import ROOT2
    from s2b.onboard.reflect import read
    from scripts import render_rua

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", nargs="+")
    p.add_argument("--root", type=Path, default=ROOT2)
    p.add_argument("--cards", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    jobs = list(catalog(a.root, a.parts))[: a.limit]
    if not jobs:
        raise ValueError("no complete rollouts")
    assert len(jobs) == len(set(j[1] for j in jobs))
    if a.verify:
        render_rua.verify(a.root, jobs, a.workers, "training" if not a.parts else "-".join(a.parts))
        return
    todo = {}
    for src, dst, mode in jobs:
        if dst.is_file() and dst.with_suffix(".json").exists():
            continue
        loc = read(src / "environment.json")["locoman"]["scene"]
        assert loc.startswith("demo_")
        todo.setdefault(loc, []).append((src, dst, mode))
    n = sum(len(items) for items in todo.values())
    print(len(jobs), "total", n, "new", flush=True)
    now = time.monotonic()
    with ProcessPoolExecutor(
        a.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init, initargs=(a.cards,)
    ) as pool:
        tasks = [
            pool.submit(group, items[j : j + 12])
            for items in sorted(todo.values(), key=lambda items: -len(items))
            for j in range(0, len(items), 12)
        ]
        done = 0
        for i, f in enumerate(as_completed(tasks), 1):
            done += f.result()
            if i % 8 == 1 or done == n:
                print(done, n, round(time.monotonic() - now, 2), flush=True)


if __name__ == "__main__":
    main()
