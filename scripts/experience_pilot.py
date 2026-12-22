"""Smoke tests on development resets only, before locking the V2 bank."""

import argparse

from s2b.agent import save
from s2b.experience import episode
from s2b.experience.ground import V1
from s2b.experience.practice import parallel
from s2b.experience.resets import TRAIN, ids, setup
from s2b.onboard.reflect import read
from scripts.experience_audit import prove


def pilot(i, port):
    if i not in ids("dev"):
        raise ValueError("development resets only")
    folder = TRAIN / "pilot" / f"{i:06d}"
    params = V1 / "relative.json"
    bank = TRAIN / "bank"
    if not (folder / "complete.json").exists():
        episode.run(setup(i), folder, read(params), bank, port, training=True)
    proof = prove(folder, bank, params)
    d = read(folder / "plan/decision.json")
    return dict(**proof, program=d["program"], reason=d.get("declined"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--ports", type=int, nargs="+", default=list(range(18700, 18708)))
    parser.add_argument("--examples", type=int, nargs="+", required=True)
    a = parser.parse_args()
    results = parallel(pilot, [(i, a.ports[j % len(a.ports)]) for j, i in enumerate(a.examples)], a.workers)
    save(TRAIN / "pilot/audit.json", results)
    for r in results:
        print(r, flush=True)
