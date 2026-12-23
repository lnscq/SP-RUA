"""Offline video, command replay and original LocoMan state replay for training comparisons."""

import argparse
import math
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

NAMES = {
    "feedback": "8B 抓取与投放复核",
    "loaded": "8B 持物重观察",
    "guard": "8B 复核握持",
    "reach": "8B 接续与分段伸手",
    "coupled": "8B 双手协调与接续",
    "access": "8B 接续与开口操作",
    "servo": "8B 接续与手部纠偏",
    "repair": "8B 原补救策略",
    "local": "8B 当前姿态接续",
    "select": "8B 接续与技能选择",
    "learned": "8B 接续与效果预测",
}
STEPS = {
    "over_opening": "确认开盖，持物移到开口上方",
    "align_release": "保持握持，重新对准开口",
    "press_and_check": "保持握持，尝试踩踏并检查开口",
    "check_receiver": "保持握持，转身看清接收区域",
    "hold_load": "保持握持，等待通道确认",
    "clear_jam": "单指受阻，退回重抓",
    "delayed_pinch": "包络抓取，到位后放开",
    "enclose": "闭合前修正手指位置",
    "uncage": "采用下降时逐渐松手的抓取",
    "wide_contact": "放宽包络，等待接触稳定",
    "original_route": "按原路径接近",
    "scan_here": "在当前站位重新观察",
    "inspect_again": "短暂停留，重新复核",
    "adjust_pull": "调整手腕，再次拉取",
    "push_on": "调整掌位后继续推",
    "recenter": "重定抓点，尝试再次抓取",
    "approach_again": "从现有站位重新接近",
    "push_panel": "使用可见表面重算推行路线",
    "direct_strike": "用脚尖向前击打",
    "lower_grip": "移动到更低的接触点",
    "close_panel": "推回已打开的机构",
}


def correction(changes, k):
    """k is local to the post-scan controller, like the ticks in changes.json."""
    for row in reversed(changes):
        j = row.get("tick")
        if j is None or j > k:
            continue
        if row.get("event") == "stage_entry" and k < row["until"]:
            return "先前伸再合拢", f"双视角确认   ·   剩余前伸差 {row['residual_m'] * 1000:.0f} mm"
        if row.get("event") == "free_flank" and k < 250:
            hand = "左手" if row["hand"] == "left" else "右手"
            return "避开侧面突出物", f"根据多视角外轮廓改用{hand}接近"
        if row.get("event") == "single_digit" and k < j + 96:
            return "复核抓取", "仅一根手指持续受阻，两帧仍在原处看到目标"
        if row.get("check") == "visible_opening" and row.get("executed") == "release" and k < j + 55:
            return "开口显露时松手", "两帧开口复核   ·   由 8B 选择松手"
        if row.get("event") == "high_clearance" and row["begin"] <= k < row["until"]:
            return "持物移到盖板上方", "预留翻盖空间，等待开口确认"
        if row.get("event") in ("reserve_arc", "outside_arc") and k < row["until"]:
            return (
                "移出手指扫过的范围",
                f"闭合前沿外侧绕行   ·   掌位修正 {1000 * math.hypot(*row['shift']):.0f} mm",
            )
        if row.get("event") == "aim_from_top" and k < j + 54:
            return "开手接近", f"根据两帧顶部特征修正抓点 {1000 * math.hypot(*row['shift']):.0f} mm"
        if row.get("event") == "place_toe" and k < row["until"]:
            return "调整最后一步", f"根据脚踝位置修正落脚参考 {1000 * math.hypot(*row['shift']):.0f} mm"
        if row.get("event") == "protect_upright" and k < j + 44:
            return "调整侧向间隙", f"高瘦物体，修正掌位 {1000 * math.hypot(*row['shift']):.0f} mm"
        if row.get("event") == "preclose_residual" and k < j + 82:
            d = math.hypot(*row["shift"])
            return "闭手前校正掌位", f"腕部参考偏移 {d * 1000:.0f} mm   ·   编码器未见阻挡"
        if row.get("event") == "panel_normal" and k < 430:
            return "重估推行平面", f"按三帧 RGB 修正方向 {math.degrees(row['angle_change_rad']):.0f}°"
        if row.get("event") == "common_carry_height" and k < row["until"]:
            return "同步调整双手搬运高度", f"降低 {row['reduction_m'] * 1000:.0f} mm   ·   保持双掌间距"
        if row.get("event") == "sweep_trim" and k < j + 80:
            return "指尖横向对准物体", f"根据新画面再修正 {1000 * math.hypot(*row['shift']):.0f} mm"
        if row.get("event") == "sweep_clearance" and row["entry"] <= k < row["end"]:
            return "越过目标再向内扫", f"增加跨越高度 {1000 * row['rise_m']:.0f} mm"
        if row.get("event") == "approach_surface" and row["entry"] <= k < row["reach"] + 38:
            return "调整上层放置高度", (
                f"降低参考 {1000 * row['lower_m']:.0f} mm   ·   过边沿预留 {1000 * row['edge_reserve_m']:.0f} mm"
            )
    return None


def setup():
    from scripts import subgoal_render as film

    old = film.describe
    film.NAMES.update(NAMES)
    film.STEPS.update(STEPS)

    def describe(event, changes, k, mode):
        if event and event.get("invalid"):
            return "决策无效", "执行回退分支，未获得有效模型选择"
        extra = correction(changes, k)
        if extra:
            return extra
        result = old(event, changes, k, "repair" if mode in NAMES else mode)
        if event and event.get("detail", {}).get("continuation"):
            detail = event["detail"]["continuation"]
            return result[0], f"从当前姿态接续   ·   新增 {detail['ticks'] / 50:.2f} s"
        return result

    film.describe = describe


def init(source):
    worker = mp.current_process()._identity
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(((worker or (1,))[0] - 1) % 8)
    # A later edit of the working tree must not affect replay of an earlier batch.
    sys.path.insert(0, str(source.resolve()))
    # scripts is already imported by the worker. Give its frozen controller
    # wrapper precedence during exact replay of older experiments.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "scripts.run_continuation", source / "scripts/run_continuation.py"
    )
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    sys.modules[spec.name] = wrapper
    setup()


def commands(folder, variant):
    import numpy as np
    from PIL import Image

    from s2b.experience import policy
    from s2b.model import DT
    from s2b.onboard.body import Lens, Tracker, standby
    from s2b.onboard.reflect import read
    from s2b.replan.supervisor import RepairSupervisor
    from s2b.rua.episode import scan_cmd
    from scripts.run_continuation import LOCK, STORE, responses
    from scripts.subgoal_audit import sensors

    meta = read(folder / "result.json")
    scan, _ = scan_cmd()
    nscan = len(scan.ref) - 1
    ctrl = Tracker()
    hold = standby(ctrl.odom.w)
    cal = read(folder / "input/calibration.json")
    lens = Lens(*(np.array(cal[k]) for k in ("K", "mount", "quat")))
    gaze = read(folder / "gaze.json")
    count = 0
    with tempfile.TemporaryDirectory(dir=STORE) as scratch:
        scratch = Path(scratch)
        input_folder = scratch / "input"
        input_folder.mkdir()
        for src in (folder / "input").iterdir():
            if src.name.startswith("rgb_") or src.name in ("calibration.json", "observation.json"):
                shutil.copyfile(src, input_folder / src.name)
        with responses(scratch, folder, replay=True) as questions:
            runner = None
            for i, sample, stream in sensors(folder):
                ctrl.odom.update(sample)
                if i < 0:
                    ctrl.act(hold, 0)
                    continue
                if i < nscan:
                    body, fingers = ctrl.act(scan, i)
                    if i == nscan - 1:
                        start_pose = ctrl.odom.poses.copy()
                else:
                    if runner is None:
                        bank = LOCK / "bank"
                        memory = read(LOCK / "relative.json")
                        base, rec = policy.plan(input_folder, scratch / "plan", memory, bank)
                        inputs = (
                            base,
                            rec,
                            input_folder,
                            scratch / "plan",
                            bank,
                            memory,
                            nscan,
                            round(meta["seconds"] / DT),
                        )
                        if variant == "repair":
                            runner = RepairSupervisor(*inputs)
                        else:
                            from continuation.supervisor import AdaptiveSupervisor

                            args = {"start_pose": start_pose} if variant == "learned" else {}
                            runner = AdaptiveSupervisor(*inputs, variant=variant, **args)
                    k = min(i - nscan, len(runner.cmd.ref) - 1)
                    rgb = None
                    if runner.needs_image(k):
                        view = gaze[count]
                        if view["sample"] != k or view["image"] != f"check_{k:04d}.png":
                            raise AssertionError("replay camera clock")
                        rgb = np.asarray(Image.open(folder / "input" / view["image"]))
                        count += 1
                    runner.step(k, ctrl.odom, stream["fingers"][i - nscan], rgb, lens)
                    body, fingers = ctrl.act(runner.committed(k), k)
                if not np.array_equal(body, stream["body"][i]) or not np.array_equal(
                    fingers, stream["hands"][i]
                ):
                    raise AssertionError(f"control differs at {i}")
        if count != len(gaze) or len(questions["shared"]) != len(
            list((folder / "plan").rglob("request.json"))
        ):
            raise AssertionError("incomplete sensor replay")
    return {
        "identical": True,
        "steps": len(stream["body"]),
        "images": count,
        "requests": len(questions["shared"]),
    }


def review(folder, exact):
    from s2b.experience.resets import register
    from s2b.locoman.freeze import checksum
    from s2b.onboard.reflect import read
    from scripts.experience_audit import verify_camera
    from scripts.experience_rua import batch
    from scripts.experience_verify import check_trace
    from scripts.replan_report import check_film
    from scripts.subgoal_render import render

    register()
    meta = read(folder / "complete.json")
    cond = read(folder / "condition.json")
    if not meta["training"] or not cond["training_only"]:
        raise ValueError("training runs only")
    for key, val in meta["hashes"].items():
        if checksum(folder / key) != val:
            raise ValueError(f"changed file {folder}/{key}")
    render(folder)
    check_film(folder / "review.mp4", read(folder / "result.json")["control_steps"])
    record = {
        "video": checksum(folder / "review.mp4"),
        "views": verify_camera(folder),
        "score": check_trace(folder),
        "record": checksum(folder / "complete.json"),
    }
    if exact:
        record["control"] = commands(folder, cond["mode"])
    batch.atomic(folder / "verify.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--ids", type=int, nargs="+")
    args = parser.parse_args()
    from scripts.experience_rua import batch
    from scripts.run_continuation import child, read

    root = child(args.name)
    manifest = read(root / "manifest.json")
    check_sources(root, manifest)
    folders = [root / f"{r['id']:06d}" for r in manifest["rows"] if not args.ids or r["id"] in args.ids]
    verified = {}
    errors = {}
    with ProcessPoolExecutor(
        args.workers, mp_context=mp.get_context("spawn"), initializer=init, initargs=(root / "source",)
    ) as pool:
        jobs = {pool.submit(review, f, args.exact): f for f in folders}
        for j in as_completed(jobs):
            f = jobs[j]
            if j.exception():
                errors[f.name] = repr(j.exception())
                print("ERROR", f.name, j.exception(), flush=True)
            else:
                verified[f.name] = j.result()
                print("VERIFIED", len(verified), f.name, flush=True)
    if not args.ids:
        batch.atomic(root / "reviews.json", {"checked": verified, "errors": errors})
    if errors:
        raise RuntimeError(errors)


def check_sources(root, manifest):
    from s2b.locoman.freeze import checksum
    from s2b.model import ROOT

    for key, digest in manifest["sources"].items():
        snapshot = key.startswith("continuation/") or key == "scripts/run_continuation.py"
        base = root / "source" if snapshot else ROOT
        if checksum(base / key) != digest:
            raise ValueError(f"changed source {key}")


if __name__ == "__main__":
    main()
