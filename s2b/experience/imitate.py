"""Repeat the selected ILC tracks with the head camera for later image-based alignment."""

import argparse

import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from .learn import DEST, PRIOR, raw
from .practice import execute, load_command, load_signal, parallel
from .probe import contacts
from .resets import TRAIN, ids

CLIPS = TRAIN / "candidate"


def chosen(i):
    path = DEST / f"{i:06d}"
    rec = read(path / "progress.json")
    k = rec["best"]
    cmd = load_command(path / f"{k:02d}") if k else raw(i)
    return cmd, rec["history"][k]


def capture(i):
    dst = CLIPS / f"{i:06d}"
    if (dst / "experience.json").is_file():
        return read(dst / "experience.json")
    cmd, rec = chosen(i)
    n = len(cmd.ref)
    looks = set(contacts(cmd) + [n - 1, n + 59])
    signal = execute(i, cmd, dst, looks=looks, ticks=n + 60)
    saved = DEST / f"{i:06d}" / f"{rec['round']:02d}" if rec["round"] else PRIOR / f"{i:06d}"
    expected = load_signal(saved)
    discrepancy = max(float(np.max(np.abs(x[: n - 1] - expected[k]))) for k, x in signal.items())
    row = dict(episode=i, best=rec["round"], confidence=rec["fit"], max_feedback_deviation=discrepancy)
    save(dst / "experience.json", row)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=18)
    opt = p.parse_args()
    samples = ids("train")
    rng = np.random.default_rng(839)
    rng.shuffle(samples)
    rows = parallel(capture, [(i,) for i in samples], opt.workers)
    save(CLIPS / "summary.json", sorted(rows, key=lambda r: r["episode"]))
    print("maximum difference", max(r["max_feedback_deviation"] for r in rows))
