"""Matched, training-only interventions. Never expose variant, offset or reset files to the planner."""

import argparse
import os

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.rua import client

from .ground import V1
from .practice import parallel
from .resets import TRAIN, index
from .scan import capture
from .semantics import infer


def training_starts():
    for row in index().values():
        for i in row["train"][:3]:
            yield i


def offset(i, v):
    rng = np.random.default_rng([247651, i, v])
    angle = rng.uniform(-np.pi, np.pi)
    radius = rng.uniform(0.029, 0.054)
    body = (
        [0.0, 0.0, 0.0]
        if v == 1
        else [rng.uniform(-0.048, 0.018), rng.uniform(-0.053, 0.053), rng.uniform(-0.102, 0.102)]
    )
    return [*body, float(radius * np.cos(angle)), float(radius * np.sin(angle))]


def folder(i, v=0):
    if not v:
        return TRAIN / "scan" / f"{i:06d}"
    return TRAIN / "object" / f"{i:06d}" / f"{v:02d}"


def sample(i, v):
    return capture(i, folder(i, v), offset(i, v))


def vision(i, v, port):
    os.environ["VLM_PORT"] = str(port)
    path = folder(i, v)
    dst = path / "plan"
    if not (dst / "decision.json").exists():
        client.plan(path / "input", dst, read(V1 / "relative.json"), V1 / "bank")
    other = path / "semantic"
    if not (other / "semantic.json").exists():
        infer(path / "input", other)
    return i, v, read(dst / "decision.json")["program"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["sample", "vision"])
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--ports", nargs="+", type=int, default=[18700, 18701, 18702, 18703])
    a = p.parse_args()
    jobs = [(i, v) for v in (1, 2) for i in training_starts()]
    if a.part == "sample":
        save(TRAIN / "object/index.json", [dict(start=i, variant=v, transform=offset(i, v)) for i, v in jobs])
        parallel(sample, jobs, a.workers)
    else:
        parallel(vision, [(i, v, a.ports[j % len(a.ports)]) for j, (i, v) in enumerate(jobs)], a.workers)
