"""All six long-horizon tasks. Fixed scene_00 playback with the full 20-start counts alongside."""

import subprocess

import cv2
from PIL import Image, ImageDraw

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from scripts.continuation_rua import RUN
from scripts.continuation_rua_grid import group, table
from scripts.render import BACKGROUND, PALE, TEAL, WHITE, movie, text

N = 150
HOLD = 15
FPS = 12.5
ORANGE = "#FFC071"
PANEL = "#1A3043"
DIM = "#41566B"


def panel(task, cases):
    canvas = Image.new("RGB", (1920, 1080), "#07131E")
    d = ImageDraw.Draw(canvas)
    number = int(task["task"][-1])
    text(d, 48, 49, f"LOCOMAN-BASE    /    长程任务      {number:02d}  /  06", 26, TEAL, True)
    text(d, 1870, 49, "G1 + 灵心 O6    ·    Sparse5    ·    Qwen3-VL-8B", 24, PALE, False, "rm")
    text(d, 46, 126, task["name"], 45, WHITE, True)
    sec = float(cases[0]["seconds"])
    text(d, 1870, 126, f"固定展示 scene_00     /     {sec * FPS / N:.2f} 倍速", 26, PALE, False, "rm")
    d.rounded_rectangle((1356, 188, 1872, 908), 16, fill=PANEL)
    text(d, 1388, 232, "全部 20 个起点", 25, TEAL, True)
    text(d, 1388, 296, "整题通过", 24, PALE)
    text(d, 1839, 296, f"{task['full']} / 20", 37, WHITE, True, "rm")
    text(d, 1388, 359, "场均得分", 24, PALE)
    text(d, 1839, 359, f"{task['mean_completion']:.2%}", 37, WHITE, True, "rm")
    d.line((1388, 412, 1840, 412), fill=DIM, width=2)
    text(d, 1388, 453, "官方子目标", 23, TEAL, True)
    text(d, 1839, 453, "达成场次", 20, PALE, False, "rm")
    for j, goal in enumerate(task["goals"]):
        y = 515 + 100 * j
        n = goal["completed"]
        text(d, 1388, y, f"{j + 1}   {goal['name']}", 23, WHITE)
        text(d, 1840, y, f"{n}/20", 22, PALE, True, "rm")
        d.rounded_rectangle((1388, y + 31, 1840, y + 40), 4, fill=DIM)
        if n:
            d.rounded_rectangle((1388, y + 31, 1388 + round(452 * n / 20), y + 40), 4, fill=TEAL)
    for j, r in enumerate(cases):
        x = 1388 + 23 * j
        color = TEAL if r["status"] == "success" else ORANGE if int(r["completed_steps"]) else DIM
        d.rounded_rectangle((x, 811, x + 16, 837), 3, fill=color)
    text(d, 1388, 867, "起点 00 至 19，按编号从左到右排列", 19, PALE)
    sample = cases[0]
    d.rounded_rectangle((48, 938, 1328, 1032), 12, fill=BACKGROUND)
    text(d, 73, 984, "第 00 场终局", 23, PALE, True)
    done = int(sample["completed_steps"])
    passed = sample["status"] == "success"
    result = "通过" if passed else "部分完成" if done else "未完成"
    text(
        d,
        300,
        984,
        f"{result}    {done}/{task['max_score']}",
        29,
        TEAL if passed else ORANGE if done else WHITE,
        True,
    )
    text(d, 1300, 984, f"仿真时长   {sec:.2f} 秒     ·     仅整题通过计入 Pass@1", 23, PALE, False, "rm")
    for x, color, caption in [(1360, TEAL, "通过"), (1505, ORANGE, "部分完成"), (1712, DIM, "未完成")]:
        d.rounded_rectangle((x, 972, x + 22, 994), 3, fill=color)
        text(d, x + 36, 982, caption, 23, WHITE)
    return canvas


def frames(task, cases):
    scene = cases[0]
    video = RUN / scene["video"]
    if scene["scene"] != "scene_00" or checksum(video) != scene["video_sha256"]:
        raise ValueError("expected verified scene_00")
    canvas = panel(task, cases)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    count = int(scene["decoded_frames"])
    idx = -1
    try:
        for j in range(N):
            target = round((count - 1) * j / (N - 1))
            while idx < target:
                if not cap.grab():
                    raise ValueError("missing source frame")
                idx += 1
            ok, frame = cap.retrieve()
            if not ok or frame.shape != (720, 1280, 3):
                raise ValueError("unexpected source frame")
            canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (48, 188))
            yield canvas
        for _ in range(HOLD):
            yield canvas
    finally:
        cap.release()


def main():
    report = read(RUN / "report.json")
    cases = group(table(RUN, "scenes.csv"), report)
    tasks = report["long_tasks"]
    if len(tasks) != 6:
        raise ValueError("missing long tasks")
    tmp = RUN / "long_horizon.part.mp4"
    writer = movie(tmp, 1920, 1080, FPS)
    try:
        for t in tasks:
            for frame in frames(t, cases[t["task"]]):
                writer.stdin.write(frame.tobytes())
            print(t["task"], flush=True)
    finally:
        writer.stdin.close()
        code = writer.wait()
    if code != 0:
        raise RuntimeError(f"encoder exited with {code}")
    n = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(tmp),
        ],
        stderr=subprocess.STDOUT,
    )
    if int(n) != len(tasks) * (N + HOLD):
        raise ValueError("truncated overview")
    tmp.replace(RUN / "long_horizon.mp4")


if __name__ == "__main__":
    main()
