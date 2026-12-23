"""Freeze an advisory effect model with a geometric coverage check and no episode records."""

import numpy as np

from continuation.effect import coverage, envelope
from s2b.agent import save
from s2b.experience.resets import TRAIN, ids
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read


def main():
    from scripts.continuation_effect import FAMILIES, ROOT_OUT

    metrics = read(ROOT_OUT / "metrics.json")
    train = set(ids("train"))
    atlas = {}
    for name in FAMILIES:
        path = TRAIN / name / "deposits.json"
        if checksum(path) != metrics["data"]["source"][name]:
            raise ValueError("training signal changed")
        for row in read(path):
            i = row["episode"]
            if i not in train:
                raise ValueError("training only")
            probe = envelope(row["features"])
            if not np.allclose(atlas.setdefault(i, probe), probe):
                raise ValueError("multiple observations for a single start")
    file = ROOT_OUT / "effect.npz"
    if checksum(file) != metrics["model"]:
        raise ValueError("weights changed")
    with np.load(file, allow_pickle=False) as weights:
        export = {k: weights[k] for k in weights.files}
    export["atlas"] = np.stack(list(atlas.values()))
    with np.load(ROOT_OUT / "rows.npz", allow_pickle=False) as rows:
        summary = {}
        for key in ("fold", "group"):
            labels = rows[key]
            trial = rows["episode"]
            mask = np.zeros(len(labels), dtype=bool)
            for k in set(labels):
                selected = labels == k
                other = np.stack([atlas[i] for i in sorted(set(trial[~selected]))])
                for i in set(trial[selected]):
                    ok, _ = coverage(atlas[i], other)
                    mask[trial == i] = ok
            summary[key] = {"n": len(mask), "covered": int(mask.sum()), "starts": len(set(trial[mask]))}
    path = ROOT / "continuation/effect.npz"
    np.savez_compressed(path, **export)
    save(ROOT_OUT / "coverage.json", {"splits": summary, "export": checksum(path)})
    print(summary)


if __name__ == "__main__":
    main()
