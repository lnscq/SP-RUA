"""Expose only the policy-side scan and agent outputs when preparing a practice candidate."""

import argparse

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.onboard.vision import View

from .hardware import mechanism, sense
from .practice import parallel
from .probe import initial
from .resets import TRAIN, ids


def read_plan(folder):
    semantic = read(folder / "semantic/semantic.json")
    moves = read(folder / "plan/intent.json")["moves"] if (folder / "plan/intent.json").is_file() else []
    text = read(folder / "input/observation.json")["instruction"]
    return text, semantic, moves


def observe(i):
    root = initial(i)
    text, sem, moves = read_plan(root)
    op = mechanism(text, sem, moves)
    if not op:
        return None
    try:
        features = sense(View(root / "input"), op, sem, moves)
        return dict(i=i, op=op, features=features)
    except ValueError as exc:
        return dict(i=i, op=op, error=str(exc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--dest", default="hardware")
    opt = p.parse_args()
    rows = [r for r in parallel(observe, [(i,) for i in ids("train") + ids("dev")], opt.workers) if r]
    save(TRAIN / (opt.dest + ".json"), rows)
    for r in rows:
        f = r.get("features", {})
        print(
            r["i"],
            r["op"],
            r.get("error", ""),
            [
                round(x, 3)
                for x in [
                    *f.get("center", []),
                    *[f.get(k, 0) for k in ("angle", "width", "height", "projection")],
                ]
            ],
        )
