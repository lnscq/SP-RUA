"""Extra head-camera checkpoints for visual alignment of a retrieved movement."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from s2b.onboard.reflect import read
from s2b.rua.demonstrations import download
from s2b.rua.rehearse import HUMAN

cv2.setNumThreads(1)
FRACTIONS = (0.30, 0.58, 0.78)


def ingest(job):
    root, i = job
    dst = root / f"{i:06d}.npz"
    if dst.exists():
        return i
    record = read(HUMAN / f"{i:06d}.json")
    path = dst.with_suffix(".mp4")
    path.write_bytes(download(record["video"]))
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        frames = []
        size = video.get(cv2.CAP_PROP_FRAME_COUNT)
        for frac in FRACTIONS:
            video.set(cv2.CAP_PROP_POS_FRAMES, round(frac * (size - 1)))
            ok, img = video.read()
            if not ok:
                raise ValueError("cannot decode demonstration")
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        np.savez_compressed(dst, gray=np.stack(frames))
    finally:
        video.release()
        path.unlink(missing_ok=True)
    return i


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    ids = read(HUMAN / "index.json")["selected"]
    with ThreadPoolExecutor(10) as pool:
        for j, idx in enumerate(pool.map(ingest, [(args.root, i) for i in ids]), 1):
            if j % 20 == 0:
                print(j, len(ids), flush=True)
    print("ok", len(ids))


if __name__ == "__main__":
    main()
