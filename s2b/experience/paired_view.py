"""Revisit two-hand practice without re-running any physics or using scene labels."""

import argparse

import cv2
import numpy as np

from s2b.agent import save
from s2b.onboard.reflect import read

from .outcomes import Shots
from .practice import load_signal, parallel
from .resets import TRAIN
from .share import DEST, ranking, select
from .shifts import folder
from .support import Surface, evidence


def cache(src, r):
    i = r["episode"]
    v = r.get("variation", 0)
    path = src if not v else src / f"shift{v}"
    path = path / f"{i:06d}" / f"{r['candidate']:04d}"
    shots = Shots(path)
    source = folder(i, v) / "input"
    obs = read(source / "observation.json")["frames"][0]
    rgb = cv2.imread(str(source / obs["image"]))
    model = Surface(shots.f, rgb, shots.K, np.array(obs["origin"]), np.array(obs["axes"]))
    poses = load_signal(path)["poses"]
    stages = {}
    for name in ("grasp", "steady", "transport", "position", "observe"):
        if name not in shots.clock:
            continue
        j = round(50 * shots.clock[name][1])
        img, o, a = shots.view(name)
        if name == "observe" and "position" in shots.clock:
            goal = np.array(shots.f["goal"])
            goal[2] += shots.f["height"]
            angle = stages["position"]["angle"] if stages["position"] else shots.f.get("angle_goal", 0.0)
            stages[name] = model.measure(img, o, a, goal, angle, span=0.093)
        else:
            stages[name] = model.in_hand(img, o, a, poses[j], r["params"]["style"] != "clamp")
    trial = dict(r, surface=stages, proprio=r["reward"])
    scores = evidence(
        [stages[key] for key in ("steady", "transport", "position", "observe") if key in stages]
    )
    # Unknown visibility is not credited. Retain the finger and palm tests in the score.
    carry = min(scores[:-1]) if len(scores) > 1 else scores[0]
    trial["reward"] = float(
        0.29 * r["reward"] + 0.32 * scores[0] + 0.23 * carry + 0.16 * min(scores[-1], carry)
    )
    return trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--test", action="store_true")
    p.add_argument("--folders", nargs="+", default=["convey", "bearing"])
    p.add_argument("--rerank", action="store_true")
    a = p.parse_args()
    src = DEST / "pair"
    if a.rerank or a.test:
        data = read(src / "summary.json")
        examples = data["trials"]
        if a.test:
            examples = [r for r in examples if not r["variation"]]
        results = parallel(cache, [(src, r) for r in examples], a.workers)
        if a.test:
            for row in results:
                print(
                    row["candidate"],
                    row["episode"],
                    np.round(evidence(row["surface"].values()), 2),
                    flush=True,
                )
            return
        training = [
            dict(r, candidate=r["candidate"] + 1000 * j)
            for j, name in enumerate(a.folders)
            for r in read(TRAIN / name / "surface.json")
        ]
        ids = {r["candidate"] for r in results}
        options = [o for o in ranking(training) if o["candidate"] in ids]
        result = select(options, results)
        result["training"] = ranking(training)
        save(src / "surface.json", result)
        return
    for tag in a.folders:
        src = TRAIN / tag
        data = read(src / "summary.json")
        result = parallel(cache, [(src, r) for r in data], a.workers)
        save(src / "surface.json", result)
        print(tag, [(q["candidate"], round(q["quality"], 3)) for q in ranking(result)][:6], flush=True)


if __name__ == "__main__":
    main()
