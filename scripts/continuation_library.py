"""Select portable approach changes from paired training starts, with no task labels in the cards."""

from collections import defaultdict

import numpy as np

from s2b.agent import save
from s2b.experience.coupling import grasp_evidence
from s2b.experience.resets import TRAIN, ids
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read


def utility(row):
    # Resistance after transport matters more than a brief obstruction on closure.
    lift, carry = [
        np.clip((row["signals"][phase]["asymmetry"] - 0.00035) / 0.0022, 0, 1)
        for phase in ("lift", "transport")
    ]
    held = min(lift, carry)
    placement = row["deposit"]
    if row["features"]["role"] == "level":
        cue = placement.get("visual", 0.0)
    else:
        cue = np.exp(-placement["error"] / 0.09)
    return float(held * (0.55 + 0.45 * cue))


def group_cards(records, train):
    rows = defaultdict(dict)
    params = {}
    for r in records:
        i = r["episode"]
        if i not in train or abs(grasp_evidence(r["signals"]) - r["held"]) > 1.0e-6:
            raise ValueError("unmatched train-only contact signal")
        key = r["candidate"]
        if key in rows[i] or params.setdefault(key, r["params"]) != r["params"]:
            raise ValueError("not a paired intervention")
        rows[i][key] = utility(r)
    shared = set.intersection(*(set(t) for t in rows.values()))
    if len(rows) < 8 or len(shared) < 2:
        raise ValueError("not enough varied starts")

    def evaluate(key):
        values = np.array([t[key] for t in rows.values()])
        return float(values.mean() - 0.5 * values.std() / np.sqrt(len(rows)))

    cards = {}
    for name, delayed in [("enclose", True), ("uncage", False)]:
        candidates = [
            k
            for k in sorted(shared)
            if bool(params[k].get("delay")) == delayed and params[k].get("fine", 0) > 0
        ]
        winner = max(candidates, key=evaluate)
        cards[name] = {
            "params": params[winner],
            "starts": len(rows),
            "evidence": round(evaluate(winner), 5),
        }
    return cards


def main():
    path = TRAIN / "guided/deposits.json"
    rows = read(path)
    cards = group_cards(rows, set(ids("train")))
    out = ROOT / "continuation/cards.json"
    save(out, {"source": checksum(path), "rows": len(rows), "cards": cards})
    for k, v in cards.items():
        print(k, v["starts"], v["evidence"], v["params"]["fine"], v["params"]["delay"])


if __name__ == "__main__":
    main()
