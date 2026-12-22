"""Build a bank of ILC-corrected local demonstrations, then compare reusable phase transitions."""

import argparse
import shutil

import cv2
import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.rua.retarget import descriptor, nearest

from .fixtures import read_plan
from .ground import V1
from .practice import execute, parallel
from .resets import TRAIN, ids
from .sequence import compile_track, request, spans
from .shifts import folder, offset, training_starts


def item(i, j, bank):
    src = TRAIN / "candidate" / f"{i:06d}"
    target = bank / f"track_{j:04d}.npz"
    if not target.exists():
        with np.load(src / "program.npz", allow_pickle=False) as data:
            ref = data["ref"]
            digits = data["fingers"]
        photos = read(src / "views.json")
        times = np.array([r["k"] for r in photos if r["k"] < len(ref)])
        # Include nearby frames before new engagements and three regular progress observations.
        wanted = [len(ref) * fraction for fraction in (0.23, 0.51, 0.78)]
        for start, end, hand in spans(digits):
            wanted.extend((start - 22, end - 21))
        keys = sorted({int(times[np.argmin(abs(times - pos))]) for pos in wanted})
        frames = np.stack([cv2.imread(str(src / f"rgb_{key:04d}.png"), cv2.IMREAD_GRAYSCALE) for key in keys])
        np.savez_compressed(target, ref=ref, fingers=digits, frames=keys, gray=frames)
    input = folder(i) / "input"
    image = np.asarray(Image.open(input / "rgb_0000.png").convert("RGB"))
    confidence = read(src / "experience.json")["confidence"]
    return dict(
        instruction=read(input / "observation.json")["instruction"], confidence=confidence
    ), descriptor(image)


def export(bank, workers):
    if not bank.exists():
        shutil.copytree(V1 / "bank", bank)
    samples = ids("train")
    meta = parallel(item, [(i, j, bank) for j, i in enumerate(samples)], workers)
    save(bank / "tracks.json", dict(skills=[r for r, _ in meta]))
    np.save(bank / "tracks.npy", np.stack([v for _, v in meta]))


def options():
    for settle, release, gain in [(0, 0, 0.8), (58, 37, 0.8), (98, 74, 1.0)]:
        yield dict(settle=settle, release=release, gain=gain)


def cases():
    base = [(i, 0) for i in ids("dev")] + [(i, 2) for i in training_starts()]
    for i, v in base:
        path = folder(i, v)
        text, sem, moves = read_plan(path)
        # A compound instruction with an unsupported first operation or a hidden prerequisite.
        if not request(text, sem, moves):
            continue
        if not (
            text.lower().startswith(("put ", "take ", "place ", "insert "))
            or (text.lower().startswith(("open ", "lift ")) and "put" in text.lower())
        ):
            continue
        if read(path / "plan/decision.json")["route"] != "demonstration":
            continue
        yield i, v


def trial(i, v, j, k, bank):
    dst = TRAIN / "sequence" / f"shift{v}" / f"{i:06d}" / f"{j:04d}"
    if (dst / "experience.json").exists():
        return read(dst / "experience.json")
    src = folder(i, v)
    text, _, _ = read_plan(src)
    rgb = np.asarray(Image.open(src / "input/rgb_0000.png"))
    tracks = read(bank / "tracks.json")
    tracks["descriptors"] = np.load(bank / "tracks.npy", allow_pickle=False)
    idx, cost = nearest(text, rgb, tracks)
    cmd, policy = compile_track(bank, idx, k)
    n = len(cmd.ref) + 20
    signal = execute(
        i,
        cmd,
        dst,
        looks=policy.looks | {0, n - 1},
        policy=policy,
        ticks=n,
        perturb=offset(i, v) if v else None,
    )
    hips = signal["poses"][:, 0, 2]
    balanced = float(np.clip((np.percentile(hips, 1) - 0.18) / 0.24, 0, 1))
    held = []
    for ev in policy.events:
        a, b, h = ev["start"], ev["finish"], ev["hand"]
        seg = signal["requests"][a : b + 1, 6 * h + 2 : 6 * h + 6]
        q = signal["fingers"][a : b + 1, 6 * h + 2 : 6 * h + 6]
        steady = (np.max(abs(np.diff(seg, axis=0, prepend=seg[:1])), 1) < 0.005) & (seg.mean(1) > 0.54)
        mask = steady & (np.arange(len(seg)) >= 115)
        stress = np.std(seg - q, axis=1) + 0.12 * np.abs(seg - q).mean(1)
        held.append(float(np.mean(stress[mask] > 0.005)) if mask.sum() > 18 else 0.0)
    retention = float(np.mean(held)) if held else 0.0
    quality = balanced * (0.32 + 0.68 * retention)
    report = dict(
        episode=i,
        variation=v,
        candidate=j,
        params=k,
        skill=idx,
        visual_cost=cost,
        changes=policy.changes,
        events=policy.events,
        retention=held,
        quality=float(quality),
        balance=balanced,
        duration=n / 50.0,
    )
    save(dst / "experience.json", report)
    return report


def select(rows):
    from .share import balanced, group_stats

    summaries = []
    for j, k in enumerate(options()):
        scores = []
        for v in (0, 2):
            values = [
                dict(r, reward=r["quality"]) for r in rows if r["candidate"] == j and r["variation"] == v
            ]
            scores.append(balanced(group_stats(values)))
        summaries.append(
            dict(
                candidate=j,
                params=k,
                balanced=scores,
                quality=0.68 * float(np.mean(scores)) + 0.32 * min(scores),
            )
        )
        print(summaries[-1], flush=True)
    return dict(chosen=max(summaries, key=lambda r: r["quality"]), options=summaries, trials=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    bank = TRAIN / "bank"
    if args.export:
        export(bank, args.workers)
    batch = list(cases())
    print(len(batch), batch, flush=True)
    records = parallel(
        trial, [(i, v, j, k, bank) for j, k in enumerate(options()) for i, v in batch], args.workers
    )
    save(TRAIN / "sequence/summary.json", select(records))
