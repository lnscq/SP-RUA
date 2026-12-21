"""Download simulator resets of published training demonstrations. No scoring or client access."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.rua.demonstrations import download
from scripts.prepare_rua import DEST, fetch


def fetch_reset(path):
    src = read(path)
    key = src["source"].rsplit("/", 1)[0] + "/model_snapshot/mujoco/model/g1/scene_43dof.xml"
    reset = DEST / key
    if not reset.resolve().is_relative_to(DEST):
        raise ValueError("nonlocal asset")
    if not reset.is_file():
        reset.parent.mkdir(parents=True, exist_ok=True)
        reset.write_bytes(download(key))
    files = []
    for element in ElementTree.parse(reset).iter():
        name = element.get("file")
        if name:
            p = (reset.parent / name).resolve()
            if not p.is_relative_to(DEST):
                raise ValueError("non-local mesh")
            if not p.is_file():
                files.append(str(p.relative_to(DEST)))
    return key, hashlib.sha256(reset.read_bytes()).hexdigest(), files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    ids = read(args.root / "index.json")["selected"]
    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(fetch_reset, [args.root / f"{i:06d}.json" for i in ids]))
        missing = sorted({k for row in rows for k in row[2]})
        print(len(rows), "training resets", len(missing), "extra training assets", flush=True)
        list(pool.map(fetch, missing))
    save(
        DEST / "data/raw_trajectories/training_resets.json",
        {str(i): dict(scene=k, sha256=h) for i, (k, h, _) in zip(ids, rows, strict=True)},
    )
    print("ok", flush=True)


if __name__ == "__main__":
    main()
