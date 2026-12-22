"""Verify the publisher's scheduler, warmup, physics checks and aggregation code."""

import argparse
from pathlib import Path

from s2b.experience.resets import DATA2
from s2b.locoman.freeze import checksum
from s2b.locoman.scene import LOC
from s2b.model import ROOT
from s2b.onboard.reflect import read

SRC = ROOT / "experience/upstream.json"
DEST = DATA2 / "upstream"


def prepare(local=None):
    from hashlib import sha256

    import requests

    meta = read(SRC)
    DEST.mkdir(exist_ok=True, parents=True)
    for name, digest in meta["files"].items():
        target = DEST / name
        if not target.exists():
            if local is not None:
                data = (local / name).read_bytes()
            else:
                response = requests.get(
                    f"https://raw.githubusercontent.com/LocoManBench/LocoMan/{meta['revision']}/eval/sync_eval_mujoco/{name}",
                    timeout=70,
                )
                response.raise_for_status()
                data = response.content
            if sha256(data).hexdigest() != digest:
                raise ValueError(name)
            target.write_bytes(data)
        if checksum(target) != digest:
            raise ValueError(name)


def load():
    import eval.sync_eval_mujoco as pkg

    meta = read(SRC)
    for name, digest in meta["criteria_modules"].items():
        if checksum(LOC / "eval" / name) != digest:
            raise ValueError(f"changed publisher checker {name}")
    for name, digest in meta["files"].items():
        if checksum(DEST / name) != digest:
            raise ValueError(f"changed publisher source {name}")
    if str(DEST) not in pkg.__path__:
        pkg.__path__.append(str(DEST))
    from eval.sync_eval_mujoco import loop, metrics, physics, run

    for module in (run, metrics, physics, loop):
        if Path(module.__file__).resolve().parent != DEST.resolve():
            raise ValueError("unexpected upstream import")
    assert run.run_loop is loop.run_loop
    return run, metrics, physics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path)
    prepare(p.parse_args().local)
    print(load())
