"""Hash policies, evaluation design, controller sources and tracker before any held-out inference."""

import argparse
import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import onnxruntime
import scipy

from s2b.agent import save
from s2b.model import ROOT
from s2b.onboard.memory import select, sha, shortlist, validate
from s2b.onboard.reflect import read, source_map

from .placement import PRACTICE, TEST

VARIANTS = ("first", "round1", "frozen")
VIEWS = ("home", *TEST)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def controller_files():
    items = [*sorted((ROOT / "s2b/onboard").glob("*.py"))]
    for names, base in [
        ("agent model policy g1_o6 curves plan sim", ROOT / "s2b"),
        ("device placement observe practice motion scene audit vision evaluate freeze", ROOT / "s2b/locoman"),
    ]:
        items.extend(base / (key + ".py") for key in names.split())
    items.extend(ROOT / "checkpoints" / ("g1_o6_grip." + ext) for ext in ("yaml", "onnx"))
    return {str(src.relative_to(ROOT)): checksum(src) for src in items}


def seal(root):
    out = root / "freeze"
    if (out / "manifest.json").exists():
        raise FileExistsError("frozen run already exists")
    if any((root / pose).exists() for pose in TEST):
        raise ValueError("seal before capturing held-out input")
    if mj.__version__ != "3.2.0":
        raise ValueError("use MuJoCo 3.2.0 for the native run")
    src = root / "train"
    final = src / "consolidated"
    memory = validate(read(final / "memory.json"))
    meta = read(final / "selection.json")
    if sha(memory) != meta["memory_sha256"]:
        raise ValueError("changed memory")
    early, stats = select(source_map(src), shortlist(read(src / "round_01" / "history.json")), [])
    save(out / "round1.json", early)
    save(out / "round1_selection.json", stats)
    save(out / "frozen.json", memory)
    save(out / "selection.json", meta)
    manifest = dict(
        version=1,
        utc=datetime.now(timezone.utc).isoformat(),
        sources=controller_files(),
        libraries={k: sha(v) for k, v in [("round1", early), ("frozen", memory)]},
        protocol=checksum(root / "protocol.txt"),
        placements={**PRACTICE, **TEST},
        condition_order=VARIANTS,
        scene="scene_10",
        versions=dict(
            mujoco=mj.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            cv2=cv2.__version__,
            onnxruntime=onnxruntime.__version__,
            python=platform.python_version(),
        ),
    )
    save(out / "manifest.json", manifest)
    print("freeze", checksum(out / "manifest.json"), manifest["libraries"])


def verify(root):
    base = root / "freeze"
    meta = read(base / "manifest.json")
    if controller_files() != meta["sources"] or checksum(root / "protocol.txt") != meta["protocol"]:
        raise ValueError("controller or protocol changed since freeze")
    if meta["versions"]["mujoco"] != mj.__version__:
        raise ValueError("replay with the same MuJoCo version")
    libraries = {"first": None}
    for tag in VARIANTS[1:]:
        bank = validate(read(base / (tag + ".json")))
        if sha(bank) != meta["libraries"][tag]:
            raise ValueError("modified memory")
        libraries[tag] = bank
    return libraries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    seal(args.root)


if __name__ == "__main__":
    main()
