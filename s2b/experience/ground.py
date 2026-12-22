"""Acquire and cache common Qwen3-VL decisions on train and development RGB."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from s2b.model import ROOT
from s2b.onboard.reflect import read
from s2b.rua import client

from .resets import TRAIN, ids

V1 = ROOT / "results/rua/pass1"


def example(i, port):
    if i in ids("validation"):
        raise ValueError("holdout is reserved")
    dst = TRAIN / "scan" / f"{i:06d}"
    os.environ["VLM_PORT"] = str(port)
    out = dst / "plan"
    if not (out / "decision.json").exists():
        client.plan(dst / "input", out, read(V1 / "relative.json"), V1 / "bank")
    return read(out / "decision.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ports", nargs="+", type=int, default=[18700, 18701, 18702, 18703])
    a = p.parse_args()
    with ProcessPoolExecutor(3 * len(a.ports)) as pool:
        futures = {
            pool.submit(example, i, a.ports[j % len(a.ports)]): i
            for j, i in enumerate(ids("train") + ids("dev"))
        }
        for j, job in enumerate(as_completed(futures), 1):
            r = job.result()
            print(j, len(futures), futures[job], r["program"], r.get("reason", ""), flush=True)
