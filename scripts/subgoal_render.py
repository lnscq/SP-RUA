"""Post-hoc review. Replay archived poses and show the exact most recent policy camera sample."""

import argparse
import multiprocessing
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from s2b.experience.resets import register
from s2b.model import ROOT
from s2b.onboard.reflect import read
from s2b.rua import backend, labels
from scripts.render import BACKGROUND, CORAL, PALE, TEAL, WHITE, movie, text

STORE = ROOT / "results/subgoal"
SIZE = (1280, 720)
NAMES = {
    "v2": "V2 原策略",
    "agent": "8B 子目标重规划",
    "geometry": "开局 8B + 固定反馈规则",
    "repair": "8B 动作检查与重规划",
}
STEPS = {
    "focus": "放大局部，重新定位",
    "revise": "根据失败原因，重选目标",
    "look_high": "抬高视角，重新采集三帧",
    "look_low": "俯身观察，重新采集三帧",
    "retry_access": "换接触点，再尝试打开",
    "widen_access": "门已部分打开，从内侧继续推开",
    "extract_object": "伸入下层，先水平带出再试抬",
    "enter_tray": "确认下层仍敞开，再进入抓取",
    "place_object": "重新定位，执行抓取和转运",
    "pull_then_sweep": "拉开、复核后再推入",
    "slide_into": "按当前开口重算推入轨迹",
    "move_load": "重新估计双手搬运路径",
    "begin": "按子目标分段执行",
    "local_pick": "从长任务中拆出单手取放",
    "look": "等待 0.30 秒后再看",
    "reaim": "更新抓点，重新生成腕轨迹",
    "grasp": "保持原抓点，执行局部纠偏",
    "withdraw": "手指无持续阻力，撤手",
    "transfer": "继续转运",
    "release": "松手并撤离",
    "sweep": "将物体推入开口",
    "repull": "换接触点，再拉一次",
    "hold": "暂停后续动作，维持当前姿态",
    "regrasp": "退回并复核抓点，尝试一次重抓",
    "replan_sweep": "重算推入路径",
    "next_stage": "执行下一段参考动作",
    "finish": "结束本段，等待判定",
    "access": "先尝试打开取放通道",
    "open_access": "重新定位把手，再尝试打开",
    "rescan": "退出并重新扫描工作区",
    "inspect_source": "回看原接触区域",
    "resweep": "修正推入方向，再尝试一次",
}


def short(value, width):
    return value if len(value) <= width else value[: width - 1] + "…"


def latest(log, tick):
    return next((x for x in reversed(log) if x["tick"] <= tick), None)


def read_trace(folder):
    path = folder / "plan/agent/timeline.json"
    return read(path) if path.exists() else []


def condition_for(folder):
    test = read(folder / "condition.json")
    # A training preflight can have an independently audited model label.
    if test["training_only"] and (folder / "duel.json").exists():
        tag = read(folder / "duel.json")
        test = {**test, "arm": tag["arm"], "label": tag["label"]}
    return test


def describe(event, changes, k, mode):
    if k < 0:
        return "侧倾采集三帧 RGB", "通过相机运动估计几何"
    if event:
        a = event["executed"]
        title = STEPS.get(a, a)
        if a == "local_pick" and "directive" in event["detail"]:
            title = "按新观测重新规划取放"
        evidence = event["evidence"]
        info = ""
        if "horizontal_shift_mm" in evidence:
            info = f"两帧估计水平偏移 {evidence['horizontal_shift_mm']} mm"
        if "compiled" in evidence:
            info = f"已编译 {len(evidence['compiled'])} 种动作"
            measured = evidence.get("measured", {})
            if "extension_mm" in measured:
                info += f"  ·  估计拉出 {measured['extension_mm']} mm"
            if "edge_pull_mm" in measured:
                info += f"  ·  把手前移 {measured['edge_pull_mm']} mm"
        if "visual_rim_check" in evidence:
            spacing = evidence["visual_rim_check"].get("rim_spacing_mm")
            info = f"复核开口  ·  边沿间距约 {spacing} mm" if spacing else "开口证据不足"
        if "resistance" in evidence:
            info = {"loaded": "手指持续受阻", "empty": "手指无持续阻力", "unknown": "手指证据不足"}[
                evidence["resistance"]
            ]
        if "wrist_delta_m" in event["detail"]:
            info += f"  ·  腕部改动 {1000 * np.linalg.norm(event['detail']['wrist_delta_m']):.0f} mm"
        if event["detail"].get("rejected"):
            info = "未满足执行条件  ·  保持姿态"
        elif "directive" in event["detail"]:
            info = event["detail"]["directive"]
        if "inserted" in event["detail"]:
            info += f"   增加 {event['detail']['inserted'] / 50:.2f} s"
        if not info:
            info = (
                "剩余子目标 " + str(len(event["remaining"])) + " 项"
                if mode in ("agent", "repair")
                else "使用传感器规则"
            )
        return title, info
    row = latest(
        [
            x
            for x in changes
            if "tick" in x and x.get("event") in ("stop", "retention", "localize", "pre_release")
        ],
        k,
    )
    if not row:
        return "执行开局选定的技能", "执行中不调用语言模型"
    if row.get("event") == "stop":
        return "停止当前动作，保持姿态", row["reason"]
    if row.get("event") == "localize":
        return "局部手眼纠偏", "依据初始估计" if row["source"] == "scan" else "修正局部抓点"
    return "手指阻力复核", str(row.get("state", "unknown"))


def generate(folder, skip=4):
    test = condition_for(folder)
    training = test["training_only"]
    if training:
        register()
    result = read(folder / "result.json")
    mode = result.get("mode", test["mode"])
    spec = read(folder / "environment.json")
    scan = read(folder / "complete.json")["scan"]
    log = read_trace(folder)
    changes = read(folder / "changes.json")
    views = [(round(r["t"] * 50), r["image"]) for r in read(folder / "input/observation.json")["frames"]]
    views.extend((scan + r["sample"], r["image"]) for r in read(folder / "gaze.json"))
    times = [t for t, _ in views]
    w = backend.world(spec)
    with np.load(folder / "archive.npz", allow_pickle=False) as archive:
        q = archive["qpos"]
    n = len(q) - 1
    assert n == result["control_steps"]
    yaw = spec["root_yaw"]
    at = gaussian_filter1d(q[:, :3], 18, axis=0, mode="nearest")
    at[:, 2] = np.clip(at[:, 2] * 0.53 + 0.32, 0.46, 0.78)
    at[:, :2] += 0.32 * np.r_[np.cos(yaw), np.sin(yaw)]
    cam = mj.MjvCamera()
    cam.azimuth = np.degrees(yaw) + 62.0
    cam.elevation = -18.0
    cam.distance = 2.44
    template = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(template)
    name = NAMES[mode]
    if test.get("arm"):
        name = test["label"] + " 全程"
    if (folder / "substitution.json").is_file():
        start = read(folder / "substitution.json")["cutoff"] / 50
        name = f"Codex CLI 从 {start:.2f} s 接管"
    text(draw, 26, 41, name + "   /   " + labels.title(result["task"]), 27, WHITE, True)
    split = "训练场实验" if training else "LocoMan 子集"
    text(draw, 1254, 41, split + "   ·   G1 + O6   /   " + result["scene"], 18, TEAL, True, "rm")
    draw.line((26, 77, 1254, 77), fill="#365068", width=2)
    text(draw, 26, 105, "全身回放", 19, WHITE, True)
    text(draw, 140, 105, "仅供事后查看", 16, PALE)
    text(draw, 582, 105, "实际机载左目 RGB  ·  最近一次采样", 19, WHITE, True)
    draw.rounded_rectangle((582, 517, 1254, 627), radius=12, fill="#192e42")
    offset = test["offset_m"]
    context = "无额外扰动" if not any(offset) else "训练设备外力测试  /  4.10 – 4.42 s"
    text(draw, 26, 674, context, 18, PALE)
    data = "训练数据" if training else "每项 10 场   /   Pass@1"
    text(draw, 1254, 674, f"LocoMan   /   {data}   /   同步控制 50 Hz", 17, PALE, False, "rm")
    last = None
    with backend.Camera(w, 534, 502) as camera:
        for tick in range(0, n, skip):
            frame = template.copy()
            cam.lookat[:] = at[tick]
            camera._set(q[tick])
            camera.r.update_scene(camera.d, camera=cam, scene_option=camera.opt)
            frame.paste(Image.fromarray(camera.r.render()), (26, 125))
            j = bisect_right(times, tick) - 1
            if j != last:
                photo = Image.open(folder / "input" / views[j][1]).convert("RGB")
                last = j
            frame.paste(photo, (582, 125))
            draw = ImageDraw.Draw(frame)
            text(draw, 1254, 105, f"采样时间  {times[j] / 50:05.2f} s", 17, PALE, False, "rm")
            event = latest(log, tick)
            title, detail = describe(event, changes, tick - scan, mode)
            text(draw, 604, 550, title, 23, TEAL, True)
            text(draw, 604, 594, short(detail, 40), 18, WHITE)
            if event:
                text(draw, 1232, 548, f"决策  {event['tick'] / 50:05.2f} s", 16, PALE, False, "rm")
            text(draw, 530, 673, f"{tick / 50:05.2f} s   /   {n / 50:05.2f} s", 18, WHITE, True)
            draw.rectangle((26, 705, 1254, 710), fill="#2e495d")
            draw.rectangle((26, 705, 26 + round(1228 * tick / n), 710), fill=TEAL)
            if tick + 100 >= n:
                passed = result["status"] == "success"
                draw.rounded_rectangle((45, 143, 264, 191), radius=6, fill=BACKGROUND)
                text(
                    draw,
                    60,
                    167,
                    ("终局通过" if passed else "终局未过")
                    + f"    {result['completed_atomic_steps']} / {result['total_atomic_steps']} 项",
                    20,
                    TEAL if passed else CORAL,
                    True,
                )
            yield frame


def render(folder):
    folder = Path(folder)
    dest = folder / "review.mp4"
    if dest.is_file():
        return
    tmp = folder / "review.partial.mp4"
    writer = movie(tmp, *SIZE, 12.5)
    try:
        for frame in generate(folder):
            writer.stdin.write(frame.tobytes())
    finally:
        writer.stdin.close()
        code = writer.wait()
    if code != 0:
        raise RuntimeError(f"encoder {code}")
    tmp.replace(dest)
    print(f"Saved {dest.relative_to(STORE)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    jobs = [
        f.parent
        for pattern in args.groups
        for f in sorted(STORE.glob(pattern + "/complete.json"))
        if not (f.parent / "review.mp4").exists()
    ]
    if args.workers == 1:
        for job in jobs:
            render(job)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(render, jobs))
