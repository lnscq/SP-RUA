"""Prepare separate RUA training resets. No labels, dynamics or test examples reach the learner."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from s2b.agent import save
from s2b.locoman.scene import DATA, load_task_timeouts, profiles
from s2b.model import ROOT
from s2b.onboard.reflect import read
from s2b.rua import backend
from s2b.rua.demonstrations import META, download
from s2b.rua.rehearse import HUMAN
from scripts.prepare_practice import fetch_reset
from scripts.prepare_rua import REV, fetch

DATA2 = ROOT / "data/rua_v2"
ROOT2 = ROOT / "results/rua_v2"
TRAIN = ROOT2 / "training"


def split(source):
    groups = {}
    old = set(read(HUMAN / "index.json")["selected"])
    for row in source:
        groups.setdefault(row["task_id"], []).append(row["episode_index"])
    rng = np.random.default_rng(2140803)
    out = {}
    for key, all_ids in sorted(groups.items()):
        train = sorted(old.intersection(all_ids))
        new = rng.choice(sorted(set(all_ids) - old), 6, replace=False).tolist()
        out[key] = {"train": train, "dev": new[:3], "validation": new[3:]}
        assert len(train) == 6
    assert len(groups) == 36
    return out


def extra(row):
    """Only retain the initial robot pose and a training scene in the equipment namespace."""
    i = row["episode_index"]
    prefix = DATA2 / "resets" / f"{i:06d}.json"
    recording = Path(row["source_recording"]).name
    src = "data/raw_trajectories/" + row["task_id"] + "/" + recording + "/data.csv"
    if not prefix.exists():
        data = download(src).split(b"\n", 2)
        names = data[0].split(b",", 11)[4:11]
        assert all(s.startswith(b"qpos:") and s.endswith(f"[qpos{j}]".encode()) for j, s in enumerate(names))
        start = [float(f) for f in data[1].split(b",", 11)[4:11]]
        assert len(start) == 7 and np.isfinite(start).all()
        save(prefix, dict(source=src, initial=start))
    assert read(prefix)["source"] == src
    name, sha, missing = fetch_reset(prefix)
    return i, dict(scene=name, sha256=sha), missing


def prepare(workers):
    (DATA2 / "resets").mkdir(exist_ok=True, parents=True)
    meta = DATA2 / "episodes.jsonl"
    if not meta.is_file():
        meta.write_bytes(download(META + "meta/episodes.jsonl"))
    source = [json.loads(line) for line in meta.read_text().splitlines()]
    groups = split(source)
    out = DATA2 / "split.json"
    manifest = dict(revision=REV, seed=2140803, groups=groups)
    if out.is_file():
        assert read(out) == manifest
    else:
        save(out, manifest)
    ids = {i for rec in groups.values() for k in ("dev", "validation") for i in rec[k]}
    assert len(ids) == 216
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(extra, row) for row in source if row["episode_index"] in ids]
        scene = {}
        assets = set()
        for j, job in enumerate(as_completed(jobs), 1):
            i, rec, missing = job.result()
            scene[str(i)] = rec
            assets.update(missing)
            if j % 12 == 0:
                print(j, len(jobs), flush=True)
        list(pool.map(fetch, sorted(assets)))
    assert len(scene) == 216
    train = read(backend.RESET_INDEX)
    share = {v["sha256"] for v in list(train.values()) + list(scene.values())}
    official = {
        r["xml_sha256"]
        for r in read(ROOT / "results/rua/preflight_final.json")
        if r["scene"].startswith("scene_")
    }
    assert len(official) == 720 and not share.intersection(official)
    save(DATA2 / "reset_index.json", dict(sorted(scene.items())))
    print(
        "reset split", len(train), len(scene), len(share), "distinct training XML, test overlap 0", flush=True
    )


@lru_cache(1)
def index():
    return read(DATA2 / "split.json")["groups"]


def ids(part):
    return sorted(i for row in index().values() for i in row[part])


def register():
    """Process-local extension, preserving all V1 files byte for byte."""
    path = DATA2 / "reset_index.json"
    if path.exists():
        backend.training_resets().update(read(path))


def setup(i, perturb=None):
    if i in ids("train"):
        key = "/".join(Path(read(HUMAN / f"{i:06d}.json")["source"]).parts[2:4])
        spec = backend.setup(key, f"demo_{i:06d}")
    else:
        register()
        row = read(DATA2 / "resets" / f"{i:06d}.json")
        key = "/".join(Path(row["source"]).parts[2:4])
        start = row["initial"]
        entry = profiles(DATA)[key]
        spec = dict(
            robot="g1_o6",
            tracker="g1_o6_grip",
            root_xy=start[:2],
            root_yaw=float(Rotation.from_quat(start[3:], scalar_first=True).as_euler("xyz")[2]),
            locoman=dict(
                task=key,
                key=key,
                scene=f"demo_{i:06d}",
                seconds=load_task_timeouts(DATA, "sonic_1_1")["seconds"][key],
                instruction=entry["prompt"],
                xml_sha256=backend.training_resets()[str(i)]["sha256"],
                camera_sha256=entry["camera_sha256"],
            ),
        )
    if perturb is not None:
        dx, dy, da = perturb[:3]
        if len(perturb) > 3:
            if len(perturb) != 5 or not spec["locoman"]["scene"].startswith("demo_"):
                raise ValueError("translation restricted to training images")
            spec["locoman"]["free_translation"] = list(perturb[3:])
        shift = Rotation.from_euler("z", spec["root_yaw"]).apply([dx, dy, 0])[:2]
        spec["root_xy"] = (np.array(spec["root_xy"]) + shift).tolist()
        spec["root_yaw"] += da
    return spec


def reset_world(spec):
    """Training equipment only. Translate free objects as a group before warmup.

    This does not query the name, size, pose, target or status of any interaction.
    All non-robot free joints receive the same shift. No measurement is returned to a policy.
    """
    import mujoco as mj

    w = backend.world(spec)
    change = spec["locoman"].get("free_translation")
    if change is not None:
        if not spec["locoman"]["scene"].startswith("demo_") or np.linalg.norm(change) > 0.09:
            raise ValueError("invalid training intervention")
        offset = Rotation.from_euler("z", spec["root_yaw"]).apply([*change, 0])[:2]
        starts = w.m.jnt_qposadr[w.m.jnt_type == mj.mjtJoint.mjJNT_FREE]
        if 0 not in starts:
            raise ValueError("robot root is not free")
        for address in starts[starts > 0]:
            w.initial[address : address + 2] += offset
        spec["locoman"]["translated_free_bodies"] = int((starts > 0).sum())
    return w


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=10)
    prepare(p.parse_args().workers)
