"""Synchronize a three-arm ablation or a before/after pair in simulator time."""

import argparse
from bisect import bisect_right

import cv2
from PIL import Image, ImageDraw

from s2b.onboard.reflect import read
from s2b.rua.labels import title
from scripts.render import BACKGROUND, CORAL, PALE, TEAL, WHITE, movie, text
from scripts.subgoal_render import (
    STORE,
    condition_for,
    describe,
    latest,
    read_trace,
    short,
)

WIDTH, HEIGHT = 1728, 1080
NAMES = {
    "v2": "V2 原策略",
    "geometry": "开局 8B + 固定反馈",
    "agent": "8B 子目标重规划",
    "repair": "8B 检查动作并补救",
    "cli": "Codex CLI · Astra",
}
COLORS = {"v2": PALE, "geometry": "#f5c582", "agent": TEAL, "repair": "#f5c582"}
COLORS["cli"] = "#f5c582"
VERDICTS = {"achieved": "判断已达成", "uncertain": "判断不确定", "failed": "判断未达成"}


class Clip:
    def __init__(self, folder):
        self.folder = folder
        self.result = read(folder / "result.json")
        self.condition = condition_for(folder)
        self.mode = self.result.get("mode", self.condition["mode"])
        if (folder / "substitution.json").is_file():
            self.mode = "cli"
            self.swap = read(folder / "substitution.json")
        self.name = NAMES[self.mode]
        self.n = self.result["control_steps"]
        header = read(folder / "complete.json")
        self.scan = header["scan"]
        self.arm = self.condition.get("arm")
        if self.arm:
            self.name = self.condition["label"] + " 全程"
        self.identity = [self.condition["split"], self.condition["offset_m"], self.result["scene"]]
        self.identity.extend(
            v
            for k, v in sorted(header["hashes"].items())
            if k.startswith("input/rgb_") or k in ("input/observation.json", "environment.json")
        )
        self.capture = cv2.VideoCapture(str(folder / "review.mp4"))
        if not self.capture.isOpened() or self.capture.get(cv2.CAP_PROP_FPS) != 12.5:
            raise ValueError("expected a full subgoal_render review at 12.5 fps")
        self.events = read_trace(folder)
        self.changes = read(folder / "changes.json")
        self.views = [
            (round(frame["t"] * 50), frame["image"])
            for frame in read(folder / "input/observation.json")["frames"]
        ]
        self.views.extend((self.scan + r["sample"], r["image"]) for r in read(folder / "gaze.json"))
        self.last = -1
        self.photo = None
        self.current = None

    def panel(self, canvas, x, tick, final):
        draw = ImageDraw.Draw(canvas)
        if tick < self.n:
            valid, raw = self.capture.read()
            if not valid or raw.shape != (720, 1280, 3):
                raise ValueError("missing synchronized frame")
            self.current = Image.fromarray(cv2.cvtColor(raw[125:627, 26:560], cv2.COLOR_BGR2RGB))
        canvas.paste(self.current, (x, 133))
        times = [t for t, _ in self.views]
        index = bisect_right(times, min(tick, self.n - 1)) - 1
        if index != self.last:
            with Image.open(self.folder / "input" / self.views[index][1]) as picture:
                self.photo = picture.convert("RGB").resize((534, 299), Image.Resampling.LANCZOS)
            self.last = index
        canvas.paste(self.photo, (x, 677))
        c = (TEAL if self.arm == "qwen" else "#f5c582") if self.arm else COLORS[self.mode]
        text(draw, x, 100, self.name, 26, c, True)
        text(draw, x, 655, "左目 RGB   /   最近采样", 18, PALE)
        text(draw, x + 534, 655, f"{times[index] / 50:.2f} s", 19, WHITE, True, "rm")
        event = latest(self.events, tick)
        action, detail = describe(event, self.changes, tick - self.scan, self.mode)
        badge = ""
        if tick < self.scan:
            action, detail = "开局扫描", "侧倾取得三帧机载图像"
        elif event and event["tick"] > 0:
            badge = f"{event['tick'] / 50:.2f} s"
            if event["executed"] == "repull":
                dz = -1000 * event["detail"]["hook_delta_m"][2]
                reason = (
                    VERDICTS[event["answer"]["verdict"]]
                    if self.mode in ("agent", "repair", "cli")
                    else "检测到指尖偏高"
                )
                detail = f"{reason}   ·   下降 {dz:.0f} mm 重新接触"
            elif event["executed"] == "reaim":
                shift = event["evidence"]["horizontal_shift_mm"]
                detail = f"两帧估计水平偏移 {shift} mm   ·   更新抓点"
            elif self.mode in ("agent", "cli") and event["executed"] == "sweep":
                detail = "模型复核开口   ·   " + VERDICTS[event["answer"]["verdict"]]
        if tick >= self.n or final:
            badge = f"终局   {self.result['completed_atomic_steps']} / {self.result['total_atomic_steps']}"
            passed = self.result["status"] == "success"
            c = TEAL if passed else CORAL
            action = ("通过" if passed else "未通过") + f"   ·   {self.n / 50:.2f} s"
            detail = (
                "本场已结束，保留最后一帧"
                if tick >= self.n
                else "按原评测条件判定"
                if self.arm
                else "本片为节选，终局取自完整记录"
            )
        text(draw, x + 534, 101, badge, 20, c, True, "rm")
        text(draw, x, 1007, short(action, 22), 23, c, True)
        text(draw, x, 1043, short(detail, 27), 18, WHITE)


def compose(folders, path, start=0.0, end=None):
    clips = [Clip(f) for f in folders]
    try:
        modes = tuple(clip.mode for clip in clips)
        duel = modes == ("repair", "repair") and tuple(c.arm for c in clips) == ("qwen", "astra")
        cli = modes in (("agent", "cli"), ("repair", "cli"))
        if cli:
            if (STORE / clips[1].swap["source"]).resolve() != clips[0].folder.resolve():
                raise ValueError("wrong CLI control")
            clips[0].name = "Qwen3-VL-8B"
        if (
            not duel and not cli and modes not in (("v2", "geometry", "agent"), ("agent", "repair"))
        ) or not all(clip.identity == clips[0].identity for clip in clips):
            raise ValueError("need matching V2/geometry/agent trials, or matching agent/repair")
        width = WIDTH if len(clips) == 3 else 1164
        lo = round(start * 12.5) * 4
        hi = max(c.n for c in clips)
        if end is not None:
            hi = min(hi, round(end * 50))
        if not 0 <= lo < min(hi, min(c.n for c in clips)):
            raise ValueError("invalid time range")
        for clip in clips:
            clip.capture.set(cv2.CAP_PROP_POS_FRAMES, lo // 4)
        src = clips[0]
        split = "开发样例" if src.condition["split"] == "dev" else "训练集内验证"
        change = "扫描后外力扰动" if any(src.condition["offset_m"]) else "无外力扰动"
        if (src.folder.parents[1] / "manifest.json").exists() and src.condition["split"] == "validation":
            split = "固定开局对照"
        if modes == ("agent", "repair") and src.condition["split"] == "validation":
            manifest = read(clips[1].folder.parents[1] / "manifest.json")
            split = "训练集内验证 · 固定前段" if manifest["base"] else "训练集内验证 · 独立推理"
        caption = f"{split}   /   {src.result['scene']}   /   {change}"
        if duel:
            dataset = "训练场" if src.condition["training_only"] else "LocoMan"
            caption = f"{dataset}   /   {src.result['scene']}   /   同起点"
        if cli:
            caption = f"训练场 {src.result['scene']}   /   {clips[1].swap['cutoff'] / 50:.2f} s 切换模型"
        base = Image.new("RGB", (width, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(base)
        heading = title(src.result["task"])
        text(draw, 32, 39, heading, 21 if duel and len(heading) > 15 else 31, WHITE, True)
        text(draw, width - 32, 39, caption, 19 if width < WIDTH else 23, PALE, False, "rm")
        draw.line((32, 72, width - 32, 72), fill="#365068", width=2)
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial.mp4")
        stream = movie(tmp, width, HEIGHT, 12.5)
        try:
            for tick in range(lo, hi, 4):
                frame = base.copy()
                for j, clip in enumerate(clips):
                    clip.panel(frame, 32 + 565 * j, tick, tick + 90 >= hi)
                draw = ImageDraw.Draw(frame)
                text(draw, width // 2, 39, f"仿真   {tick / 50:05.2f} s", 23, TEAL, True, "mm")
                draw.rectangle((32, 1068, width - 32, 1072), fill="#2e495d")
                draw.rectangle(
                    (32, 1068, 32 + round((width - 64) * (tick - lo + 4) / (hi - lo)), 1072), fill=TEAL
                )
                stream.stdin.write(frame.tobytes())
        finally:
            stream.stdin.close()
            code = stream.wait()
        if code:
            raise RuntimeError("FFmpeg failed")
        tmp.replace(path)
        print(path)
    finally:
        for clip in clips:
            clip.capture.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", metavar="RUN")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    paths = [(STORE / name).resolve() for name in [*args.runs, args.out]]
    if (
        not all(f.is_relative_to(STORE.resolve()) for f in paths)
        or paths[-1].suffix != ".mp4"
        or paths[-1].name == "review.mp4"
    ):
        p.error("use paths under results/subgoal, with a new mp4 output name")
    compose(paths[:-1], paths[-1], args.start, args.end)
