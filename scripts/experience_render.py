"""Review the sealed G1+O6 evaluation from full-body and calibrated left-camera views."""

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from s2b.experience.batch import batch
from s2b.experience.resets import ROOT2
from s2b.model import DT
from s2b.onboard.reflect import read
from s2b.rua import backend, labels
from scripts import render_rua
from scripts.render import text
from scripts.render_lift import BG, FG, GREEN, MUTED, ORANGE, PANEL
from scripts.render_onboard import head, ticks
from scripts.render_rua import FORMAL, HOLD

ROUTE = dict(
    contact="共享接触经验", sequence="分段跟踪示范", relative="原相对动作", demonstration="原示范检索"
)
OP = dict(
    pinch="单手取放",
    covered="开口受阻",
    low="低位单手",
    wide="双手夹持",
    cross="跨越",
    tread="踩压",
    draw="勾拉",
    press="压把推开",
    strike="踢击",
    swing="拉开再关合",
    sequence="分段跟踪示范",
    push="原推行",
    carry="原取放",
    kick="原瞄准踢球",
    fold_down="原下压",
    pull="原拉动",
    imitate="原示范检索",
)


PHASE = dict(
    approach="接近",
    preshape="准备手形",
    outside="手移至外侧",
    inspect="接触前复核",
    surround="包覆",
    settle="等待稳定",
    grasp="闭合与保持",
    lift="提起",
    extract="水平撤出",
    transport="转运",
    insert="送入",
    position="落放定位",
    release="松手",
    unhook="解除接触",
    withdraw="撤手",
    observe="末端保持",
    safe_wait="停止并保持",
    open="张开",
    press="施压",
    separate="分手",
    over="调整落点",
    load="试提或加载",
    steady="双掌稳定",
    reach="伸手",
    rest="等待承托",
    lower="降低",
    raise_clear="抬高避让",
    clearance="退出",
    engage="脚部接触",
    exit="离开",
    imitate="示范跟踪",
    swing="拉动",
    rotate="旋转",
    drive="推进",
    draw="勾拉",
    above="预定位",
    disengage="脱离",
)
PHASE["raise"] = "抬起"


def mode_text(tick, phases, log, route):
    if tick < 0:
        return "侧倾观测"
    stops = [entry for entry in log if entry.get("event") == "stop" and entry["tick"] <= tick]
    if stops:
        return (
            "开口未确认，暂停松手" if stops[-1]["reason"] == "opening_unconfirmed" else "试提判空，退回等待"
        )
    for key, (a, b) in phases.items():
        if a <= tick * DT <= b:
            return PHASE.get(key, "执行动作")
    if route == "demonstration":
        return "示范跟踪"
    return "执行与保持"


def full_views(w, q, src):
    loc = w.scene["locoman"]
    task = loc["task"]
    result = read(src / "result.json")
    program = read(src / "plan/decision.json")
    routing = ROUTE[program["route"]]
    name = OP.get(program["program"], program["program"])
    phases = read(src / "phases.json")
    log = read(src / "changes.json")
    hue = GREEN if result["status"] == "success" else ORANGE
    timing = read(src / "complete.json")
    azimuth = np.degrees(w.scene["root_yaw"])
    body = gaussian_filter1d(q[:, :3], 18, axis=0, mode="nearest")
    body[:, 2] = np.clip(0.55 * body[:, 2] + 0.28, 0.45, 0.75)
    yaw = w.scene["root_yaw"]
    body[:, :2] += 0.34 * np.array([np.cos(yaw), np.sin(yaw)])
    base = Image.new("RGB", FORMAL, BG)
    d = ImageDraw.Draw(base)
    text(d, 26, 43, labels.key(task) + "    " + labels.title(task), 28, FG, True)
    text(d, 1253, 42, labels.category(task) + "     /     " + loc["scene"], 21, GREEN, True, "rm")
    d.line((25, 80, 1255, 80), fill="#345166", width=2)
    text(d, 26, 109, "全身回放", 19, FG, True)
    text(d, 131, 109, "仅供评测后查看", 15, MUTED)
    text(d, 583, 109, "机载左目回放", 19, FG, True)
    text(d, 1254, 109, "Unitree G1   /   LinkerHand O6   /   Qwen3-VL-8B", 16, MUTED, False, "rm")
    d.rounded_rectangle((582, 523, 1254, 645), radius=12, fill=PANEL)
    for i, label in enumerate(["策略", "计时", "进度"]):
        text(d, 605, 548 + 36 * i, label, 17, MUTED)
    text(d, 678, 547, routing + "   /   " + name, 19, FG, True)
    text(
        d,
        1254,
        677,
        "LocoMan-Base     /     G1 + O6     /     V2     /     "
        + ("本地 Pass@1" if "chunks" in result else "工程回放 · 不计成绩"),
        17,
        MUTED,
        False,
        "rm",
    )
    steps = result["criteria"]["step_results"]
    n = result["control_steps"]
    cam = mj.MjvCamera()
    cam.azimuth = azimuth + 61.0
    cam.elevation = -17.0
    cam.distance = 2.56
    with backend.Camera(w, 536, 510) as orbit, backend.Camera(w) as eye:
        for i in ticks(n + 1, 4):
            frame = base.copy()
            t = i * DT
            cam.lookat[:] = body[i]
            orbit._set(q[i])
            orbit.r.update_scene(orbit.d, camera=cam, scene_option=orbit.opt)
            frame.paste(Image.fromarray(orbit.r.render()), (26, 135))
            frame.paste(head(eye, q[i]), (582, 135))
            d = ImageDraw.Draw(frame)
            text(d, 678, 584, f"{t:05.2f} s    /    {loc['seconds']:.0f} s", 18, FG)
            text(
                d,
                1233,
                584,
                mode_text(i - timing["scan"], phases, log, program["route"]),
                17,
                MUTED,
                False,
                "rm",
            )
            reached = sum(s["elapsed"] is not None and s["elapsed"] <= t + 1e-8 for s in steps)
            text(d, 678, 620, f"{reached} / {len(steps)}   个原子步骤", 18, FG)
            if i < n:
                msg = "成功条件需维持到时限" if result["persistent"] else "按原任务判据验收"
                text(d, 26, 677, msg, 18, MUTED)
            else:
                outcome = (
                    "完成任务"
                    if result["status"] == "success"
                    else ("到时未完成" if result["reason"] == "timeout" else "未完成")
                )
                text(d, 26, 677, outcome + f"     /     {result['completed']} 步达成", 20, hue, True)
            d.rectangle((26, 700, 1254, 705), fill=PANEL)
            d.rectangle((26, 700, 26 + 1228 * i / max(1, n), 705), fill=GREEN if i < n else hue)
            yield frame
        for _ in range(HOLD):
            yield frame


def init(cards):
    rank = multiprocessing.current_process()._identity[-1] - 1
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(cards[rank % len(cards)])
    render_rua.full_views = full_views


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT2)
    p.add_argument("--cards", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if "official_revision" in read(a.root / "pass1/manifest.json"):
        from scripts.experience_rua import locked

        locked(a.root / "pass1")
    else:
        batch.locked(a.root / "pass1")
    jobs = list(render_rua.catalog(a.root, "pass1"))
    if len(jobs) != 720 or len({r[1] for r in jobs}) != 720:
        raise ValueError("incomplete schedule")
    if a.verify:
        render_rua.verify(a.root, jobs, a.workers, "pass1")
        return
    jobs = jobs[: a.limit]
    jobs.sort(key=lambda j: -read(j[0] / "result.json")["control_steps"])
    started = time.monotonic()
    with ProcessPoolExecutor(
        a.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init, initargs=(a.cards,)
    ) as pool:
        tasks = {pool.submit(render_rua.render, job): job[1] for job in jobs}
        for i, q in enumerate(as_completed(tasks), 1):
            name, duration = q.result()
            if i == 1 or i == len(jobs) or i % 10 == 0:
                print(i, len(jobs), round(time.monotonic() - started, 1), duration, name, flush=True)


if __name__ == "__main__":
    main()
