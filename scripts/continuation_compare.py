"""Build a training-only synchronized side-by-side and verify its frames."""

import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw

from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua.labels import title
from scripts import subgoal_compare as pair
from scripts import subgoal_render as film
from scripts.continuation_review import NAMES, correction, setup
from scripts.render import BACKGROUND, PALE, TEAL, WHITE, movie, text
from scripts.run_continuation import child


def same_prefix(first, second):
    with (
        np.load(first / "local.npz", allow_pickle=False) as a,
        np.load(second / "local.npz", allow_pickle=False) as b,
    ):
        n = min(len(a["body"]), len(b["body"]))
        end = n
        for name in ("body", "hands"):
            neq = np.flatnonzero((a[name][:n] != b[name][:n]).any(axis=1))
            if len(neq):
                end = min(end, int(neq[0]))
        return end


def sync(old, new, video):
    setup()
    pair.NAMES.update(NAMES)
    pair.COLORS.update({k: TEAL for k in NAMES if k != "repair"})

    def annotate(event, changes, k, mode):
        label, detail = film.describe(event, changes, k, mode)
        if event and event["executed"] == "adjust_pull":
            shift = event["detail"]["hook_delta_m"]
            detail = f"指尖受到阻挡   ·   修正腕部 {np.linalg.norm(shift) * 1000:.0f} mm"
        return label, detail

    pair.describe = annotate
    for folder in (old, new):
        check = read(folder / "verify.json")
        if not (
            check["score"]["matched"]
            and check["control"]["identical"]
            and checksum(folder / "review.mp4") == check["video"]
            and checksum(folder / "complete.json") == check["record"]
            and read(folder / "condition.json")["training_only"]
        ):
            raise ValueError("unverified episode")
    a, b = pair.Clip(old), pair.Clip(new)
    if a.identity != b.identity or a.mode == b.mode:
        raise ValueError("need paired episodes with different interventions")
    n = max(a.n, b.n)
    cut = same_prefix(old, new)
    width, height = 1164, 1080
    split = "开发样例" if a.condition["split"] == "dev" else "训练集内验证"
    change = "同起点"
    if any(a.condition["offset_m"]):
        change = "物体受扰"
    if any(a.condition.get("start_delta", [])):
        change = "站位扰动"
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    text(draw, 32, 39, pair.short(title(a.result["task"]), 18), 23, WHITE, True)
    text(draw, width - 32, 39, f"{split}  /  {a.result['scene']}  /  {change}", 19, PALE, False, "rm")
    draw.line((32, 72, width - 32, 72), fill="#365068", width=2)
    video.parent.mkdir(exist_ok=True, parents=True)
    if video.exists():
        raise FileExistsError(video)
    tmp = video.with_suffix(".partial.mp4")
    stream = movie(tmp, width, height, 12.5)
    count = 0
    try:
        for t in range(0, n + 75, 4):
            frame = canvas.copy()
            for j, c in enumerate((a, b)):
                left = 32 + 565 * j
                c.panel(frame, left, t, False)
                if t < c.n and (note := correction(c.changes, t - c.scan)):
                    overlay = ImageDraw.Draw(frame)
                    overlay.rectangle((left, 1023, left + 533, 1060), fill=BACKGROUND)
                    text(overlay, left, 1043, pair.short(note[1], 27), 18, WHITE)
            draw = ImageDraw.Draw(frame)
            text(draw, width // 2, 39, f"仿真   {min(t, n) / 50:05.2f} s", 23, TEAL, True, "mm")
            draw.rectangle((32, 1066, width - 32, 1071), fill="#2e495d")
            draw.rectangle((32, 1066, 32 + round((width - 64) * min(n, t + 4) / n), 1071), fill=TEAL)
            if cut < n:
                x = 32 + round((width - 64) * cut / n)
                draw.rectangle((x - 2, 1062, x + 2, 1075), fill="#f5c582")
            stream.stdin.write(frame.tobytes())
            count += 1
    finally:
        a.capture.release()
        b.capture.release()
        stream.stdin.close()
        code = stream.wait()
    if code:
        raise RuntimeError("encoding failed")
    clip = cv2.VideoCapture(str(tmp))
    frames = 0
    while True:
        valid, pic = clip.read()
        if not valid:
            break
        if pic.shape != (height, width, 3):
            raise ValueError("unexpected dimensions")
        frames += 1
    if frames != count or clip.get(cv2.CAP_PROP_FPS) != 12.5:
        raise ValueError("truncated movie")
    clip.release()
    tmp.rename(video)
    save(
        video.with_suffix(".json"),
        {
            "source": [str(p.relative_to(film.STORE)) for p in (old, new)],
            "steps": [a.n, b.n],
            "identical_prefix": cut,
            "frames": frames,
            "sha256": checksum(video),
        },
    )
    print(video, frames, cut)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("trial")
    p.add_argument("id", type=int)
    a = p.parse_args()
    name = f"{a.id:06d}"
    sync(child(a.reference) / name, child(a.trial) / name, child(a.trial) / "compare" / f"{name}.mp4")
