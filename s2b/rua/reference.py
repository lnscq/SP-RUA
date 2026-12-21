"""Run the publisher's unchanged termination loop on a sealed trace.

The adapter only advances a cursor. It does not call a policy, integrate the
world, or use a second attempt. Chunk input/output slots are inert and their
temporary files are discarded. Only the checker sees the archived mjData.
"""

import argparse
import importlib
import io
import sys
import tempfile
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import mujoco as mj
import numpy as np
import requests

from s2b.locoman.freeze import checksum
from s2b.locoman.scene import WARMUP, checker
from s2b.model import DT, ROOT

from .batch import GIT_REV

DEST = ROOT / "data/rua/reference"
FILES = {
    "loop.py": "85eb1a1f9a112aec5d1bf65fd391550a3062297f7813eb3c536303a8c00ddc59",
    "policy.py": "1ef9bd9fe3ce926ceb6047ca9bf9814c8db7235be33ef7b0eb8e16417f4d55ad",
    "recording.py": "462b49402e338610bbab0349db04b1e8b3d740177bc7a7eca1a646fe4f09e059",
}


def prepare(src=None):
    DEST.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        target = DEST / name
        if not target.is_file():
            if src is not None:
                raw = (src / name).read_bytes()
            else:
                url = f"https://raw.githubusercontent.com/LocoManBench/LocoMan/{GIT_REV}/eval/sync_eval_mujoco/{name}"
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                raw = response.content
            part = target.with_suffix(".part")
            part.write_bytes(raw)
            if checksum(part) != sha:
                raise ValueError("unexpected file from upstream")
            part.replace(target)
        if checksum(target) != sha:
            raise ValueError(f"unexpected reference loop file {name}")


@lru_cache(1)
def upstream():
    for name, sha in FILES.items():
        if checksum(DEST / name) != sha:
            raise ValueError("reference scheduler changed")
    package = ModuleType("_locoman_replay")
    package.__path__ = [str(DEST)]
    sys.modules[package.__name__] = package
    return importlib.import_module(package.__name__ + ".loop").run_loop


class Cursor:
    control_dt = DT

    def __init__(self, world, qpos, qvel):
        self.model = world.m
        self.pelvis = world.kp[0]
        self.data = mj.MjData(world.m)
        self.qpos = qpos
        self.qvel = qvel
        self.substeps = round(DT / self.model.opt.timestep)
        self.index = 0
        self.place()

    def place(self):
        self.data.qpos[:] = self.qpos[self.index]
        self.data.qvel[:] = self.qvel[self.index]
        self.data.time = (WARMUP + self.index) * DT
        self.physics_steps = (WARMUP + self.index) * self.substeps
        mj.mj_forward(self.model, self.data)

    def step(self, *_):
        self.index += 1
        self.place()

    def integration_state(self):
        return np.asarray([self.index])

    def state(self):
        return dict(body_q=None, body_dq=None, angular_velocity=None, gravity=None)

    def fallen(self, height):
        return bool(self.data.xpos[self.pelvis, 2] < height or self.data.xmat[self.pelvis, 8] < 0.25)

    def stance(self, w):
        floor = self.model.geom("floor").id
        supported = set()
        for contact in self.data.contact:
            pair = (contact.geom1, contact.geom2)
            if contact.efc_address >= 0 and floor in pair:
                other = pair[1] if pair[0] == floor else pair[0]
                supported.add(int(self.model.geom_bodyid[other]))
        return [int(foot) in supported for foot in w.kp[4:]]


class TraceAdapter:
    """Satisfy the original loop's SONIC call signatures, without issuing any actions."""

    def __init__(self, output, n):
        self.output = output
        self.n = n

    def reset(self):
        pass

    def render(self, *_):
        return None

    def build(self, *_):
        return dict(state={}, video={}, q=[], timestamps=[])

    def infer(self, *_):
        return dict(
            motion_token=np.zeros((self.n, 64), np.float32),
            left_hand_close=np.zeros(self.n, np.float32),
            right_hand_close=np.zeros(self.n, np.float32),
        )

    def action(self, *_):
        return None, None, None

    def append(self, *_):
        pass


class TimedChecker:
    def __init__(self, criterion):
        self.criterion = criterion
        self.first = None

    def __getattr__(self, name):
        return getattr(self.criterion, name)

    def evaluate(self, data, elapsed):
        value = self.criterion.evaluate(data, elapsed)
        if elapsed > 0 and value["success"] and self.first is None:
            self.first = elapsed
        return value


def terminal(w, qpos, qvel):
    limit = round(w.scene["locoman"]["seconds"] / DT)
    if len(qpos) != limit + 1 or len(qvel) != limit + 1:
        raise ValueError("incomplete trajectory")
    replay = Cursor(w, qpos, qvel)
    feet = replay.stance(w)
    if replay.fallen(0.4):
        raise ValueError("episode started from fallen robot")
    goal = TimedChecker(checker(w))
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        out = Path(tmp)
        (out / "chunks").mkdir()
        adapter = TraceAdapter(out, limit)
        result = upstream()(
            replay,
            adapter,
            adapter,
            adapter,
            adapter,
            goal,
            adapter,
            execute_steps=limit,
            timeout_steps=limit,
            fall_height=0.4,
            fall_hold_steps=25,
            record_chunks=False,
        )
    result.pop("chunks")
    result["first_success_s"] = goal.first
    result["feet_on_floor_after_warmup"] = feet
    result["persistent"] = bool(getattr(goal, "persistent_success", False))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    prepare(p.parse_args().source)
    print("Verified LocoMan scheduler", GIT_REV, upstream().__name__)


if __name__ == "__main__":
    main()
