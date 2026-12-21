"""Score every registered object displacement only after all decisions have been locked."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from s2b.agent import save
from s2b.onboard.reflect import read

from .freeze import VARIANTS, checksum
from .grade import inspect, summary
from .relocate import layouts, reset_translation, verify_protocol


def one(job):
    folder, hashes, spec = job
    if read(folder / "environment.json")["scene"]["locoman"]["translation"] != spec:
        raise ValueError("unregistered object displacement")
    with reset_translation(spec):
        return inspect((folder, hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    verify_protocol(args.root)
    base = args.root / "objects"
    dest = base / "evaluation"
    sealed = read(dest / "sealed.json")
    if sealed["manifest"] != checksum(base / "protocol.json"):
        raise ValueError("modified object protocol")
    required = {
        f"evaluation/{name}/{task}/{variant}": spec
        for name, items in layouts().items()
        for task, spec in items.items()
        for variant in VARIANTS
    }
    if required.keys() != sealed["trials"].keys():
        raise ValueError("incomplete object matrix")
    jobs = [(base / name, sealed["trials"][name], spec) for name, spec in required.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, jobs))
    groups = [
        (kind, [name for name in layouts() if name.startswith(kind + "_")]) for kind in ("source", "target")
    ]
    report = summary(rows, groups)
    save(dest / "summary.json", report)
    with (dest / "matrix.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(report, flush=True)


if __name__ == "__main__":
    main()
