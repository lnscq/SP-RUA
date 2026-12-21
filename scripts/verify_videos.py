"""Fully decode each registered film and check its source, dimensions and sample count."""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from scripts.render_onboard import catalog


def probe(path):
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    spec = json.loads(out)["streams"][0]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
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
    return spec


def validate(item):
    src, dst, mode = item
    record = read(dst.with_suffix(".json"))
    if record["source"] != checksum(src / "archive.npz") or record["mp4"] != checksum(dst):
        raise ValueError(f"hash mismatch {dst}")
    stream = probe(dst)
    if (
        stream["codec_name"] != "h264"
        or [stream["width"], stream["height"]] != record["size"]
        or int(stream["nb_frames"]) != record["frames"]
        or Fraction(stream["avg_frame_rate"]) != record["fps"]
    ):
        raise ValueError(f"wrong encoding {dst}")
    seconds = (
        read(src / "result.json")["sim_seconds"]
        if mode == "formal"
        else read(src / "motion.json")["sim_seconds"]
    )
    duration = float(stream["duration"])
    if abs(duration - record["end_hold_frames"] / record["fps"] - seconds) > 2.1 / record["fps"]:
        raise ValueError(f"wrong duration {dst}")
    return dict(
        file=str(dst),
        mode=mode,
        duration_s=round(duration, 4),
        fps=record["fps"],
        frames=record["frames"],
        bytes=dst.stat().st_size,
        sha256=record["mp4"],
        trajectory_sha256=record["source"],
        decoded=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--workers", default=10, type=int)
    args = p.parse_args()
    items = list(catalog(args.root, "all"))
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(validate, items))
    for item in rows:
        item["file"] = str(Path(item["file"]).relative_to(args.root / "videos"))
    with (args.root / "videos/index.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        "decoded",
        len(rows),
        "videos",
        sum(x["frames"] for x in rows),
        "frames",
        sum(x["bytes"] for x in rows),
        "bytes",
    )


if __name__ == "__main__":
    main()
