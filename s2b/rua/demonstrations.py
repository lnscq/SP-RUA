"""Read ONLY G1 body, root and hand channels plus head images from published human demonstrations."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import local

import numpy as np
import requests

from s2b.agent import save
from scripts.prepare_rua import REV, URL

META = "data/sonic_six_mujoco_left/"
LOCAL = local()


def download(name):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for retry in range(6):
        try:
            with LOCAL.session.get(URL + name, timeout=(15, 120)) as resp:
                resp.raise_for_status()
                return resp.content
        except requests.RequestException:
            if retry == 5:
                raise
            time.sleep(2**retry)


def human(raw):
    # Select the robot columns by an explicit contiguous prefix. No records,
    # headings or numeric values after the 43rd joint enter the output.
    it = iter(raw.splitlines())
    names = next(it).split(b",", 54)[4:54]
    assert all(s.startswith(b"qpos:") and s.endswith(f"[qpos{i}]".encode()) for i, s in enumerate(names))
    joints = [s.decode().split(".")[1] for s in names[7:]]
    assert len(set(joints)) == 43 and joints[-1] == "right_hand_index_1_joint"
    body = []
    for line in it:
        if line:
            item = line.split(b",", 54)[2:54]
            body.append(np.fromstring(b",".join([item[0], *item[2:]]), sep=","))
    table = np.stack(body)
    if not np.isfinite(table).all() or table.shape[1] != 51:
        raise ValueError("missing demonstration channel")
    t = table[:, 0]
    if abs(np.median(np.diff(t)) - 0.020) > 0.002:
        raise ValueError("unrecognized timebase")
    return dict(times=t - t[0], root=table[:, 1:8], joints=np.asarray(joints), angles=table[:, 8:])


def extract(job):
    root, row = job
    i = row["episode_index"]
    prefix = root / f"{i:06d}"
    if prefix.with_suffix(".json").exists():
        return i
    recording = Path(row["source_recording"]).name
    key = "data/raw_trajectories/" + row["task_id"] + "/" + recording + "/data.csv"
    video = META + f"videos/chunk-{i // 1000:03d}/observation.images.head_camera_left/episode_{i:06d}.mp4"
    robot = human(download(key))
    if abs(len(robot["times"]) - row["length"]) > 3:
        raise ValueError("different source recording")
    np.savez_compressed(prefix.with_suffix(".npz"), **robot)
    temp = prefix.with_suffix(".part.mp4")
    temp.write_bytes(download(video))
    subprocess.run(
        [
            "ffmpeg",
            "-threads",
            "1",
            "-v",
            "error",
            "-y",
            "-i",
            str(temp),
            "-frames:v",
            "1",
            "-threads",
            "1",
            str(prefix.with_suffix(".png")),
        ],
        check=True,
    )
    temp.unlink()
    save(
        prefix.with_suffix(".json"),
        dict(
            instruction=row["tasks"][0],
            index=i,
            source=key,
            video=video,
            hash=hashlib.sha256(prefix.with_suffix(".npz").read_bytes()).hexdigest(),
        ),
    )
    return i


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--per-skill", type=int, default=6)
    a.add_argument("--workers", type=int, default=10)
    opt = a.parse_args()
    root = opt.root
    root.mkdir(exist_ok=True, parents=True)
    data = download(META + "meta/episodes.jsonl")
    groups = {}
    for line in data.splitlines():
        row = json.loads(line)
        groups.setdefault(row["task_id"], []).append(row)
    assert len(groups) == 36
    jobs = []
    for samples in groups.values():
        ordered = sorted(samples, key=lambda x: (x["length"], x["episode_index"]))
        for q in np.linspace(0.18, 0.82, opt.per_skill):
            jobs.append((root, ordered[round(q * (len(ordered) - 1))]))
    index = []
    with ThreadPoolExecutor(opt.workers) as pool:
        futures = {pool.submit(extract, job): job[1]["episode_index"] for job in jobs}
        for item in as_completed(futures):
            try:
                index.append(item.result())
            except Exception as exc:
                print("failed", futures[item], type(exc).__name__, str(exc)[:85], flush=True)
            if len(index) % 10 == 0:
                print(len(index), len(jobs), flush=True)
    if len(index) != len(jobs):
        raise SystemExit("some downloads failed, resume with the same command")
    save(root / "index.json", dict(training_revision=REV, selected=sorted(index)))
    print("saved", len(index), "human robot records", flush=True)


if __name__ == "__main__":
    main()
