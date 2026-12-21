"""Reconstruct the learned memory and tracker outputs in a sensor-only working tree."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from s2b.agent import save
from s2b.onboard.evidence import Evidence
from s2b.onboard.learn import update
from s2b.onboard.memory import decide, select, sha, shortlist
from s2b.onboard.playback import replay
from s2b.onboard.reflect import read, source_map
from s2b.onboard.repertoire import alternatives, proposals, share_prefix
from s2b.onboard.skills import signature
from s2b.onboard.vision import View, describe


def mirror(src, dst, names):
    dst.mkdir(parents=True, exist_ok=True)
    for k in names:
        if Path(k).name != k:
            raise ValueError("not a filename")
        shutil.copyfile(src / k, dst / k)


def stage_trial(src, dst):
    mirror(src, dst, ["motion.json", "sensed.npz", "views.json"])
    keys = read(dst / "views.json")["images"]
    mirror(src, dst, [img["name"] + ".png" for img in keys])


def stage_input(src, dst):
    for p in sorted((src / "input").glob("*/observation.json")):
        key = p.parent.name
        mirror(p.parent, dst / "input" / key, ["observation.json"] + [f["image"] for f in read(p)["frames"]])
        v = src / "vision" / key
        mirror(
            v,
            dst / "vision" / key,
            [k for k in ("features.json", "intent.json", "error.json") if (v / k).exists()],
        )


def stage_practice(root, tmp):
    for key in ("train", "near_l", "near_r"):
        src = root / key
        dst = tmp / key
        stage_input(src, dst)
        for match in [
            "first/*/motion.json",
            "round_*/*/*/motion.json",
            "validate/*/*/motion.json",
            "refine_*/*/*/motion.json",
        ]:
            for src_file in src.glob(match):
                stage_trial(src_file.parent, tmp / src_file.parent.relative_to(root))
    if list(tmp.rglob("archive.npz")) or list(tmp.rglob("environment.json")):
        raise RuntimeError("bad projection")


def validate_sweep(src):
    n = 0
    for p in (src / "vision").glob("*/features.json"):
        reconstructed = describe(View(src / "input" / p.parent.name), read(p.parent / "intent.json"))
        if reconstructed != read(p):
            raise ValueError(f"reconstruction differs in {p}")
        n += 1
    return n


def score_one(pair):
    return Evidence(pair[0], pair[1]).evaluate()


def verify_search(base, history, step, seed=8137):
    for path in sorted((base / "vision").glob("*/features.json")):
        text = read(base / "input" / path.parent.name / "observation.json")["instruction"]
        for i, f in enumerate(alternatives(read(path), text)):
            key = signature(f)
            files = sorted((base / f"round_{step:02d}" / key).glob("*/motion.json"))
            if not files:
                continue
            expected = proposals(
                f, len(files), seed + step * 101 + 17 * i, history.get(key, []), share_prefix(f, history)
            )
            for row, file in zip(expected, files, strict=True):
                if row != read(file)["weights"]:
                    raise ValueError("practice search output mismatch")


def rebuild(tmp, rounds, checks_config, workers):
    home = tmp / "train"
    views = [home, tmp / "near_l", tmp / "near_r"]
    reconstruct = sum(validate_sweep(base) for base in views)
    maps = [source_map(base) for base in views]
    hist = {}
    ids = []
    for j in range(1, rounds + 1):
        verify_search(home, hist, j)
        hist = update(home, j, workers)
        ids.append(sha(hist))
        if j == 1:
            early, _ = select(maps[0], shortlist(hist), [])
    selected = shortlist(hist)
    checks = []
    count = sum(len(v) for v in hist.values())
    with ProcessPoolExecutor(workers) as pool:
        for base, src in zip(views[1:], maps[1:], strict=True):
            jobs = []
            targets = []
            scores = {}
            for key, samples in selected.items():
                scores[key] = []
                for j, sample in enumerate(samples):
                    dst = base / "validate" / key / f"{j:03d}"
                    if key not in src:
                        scores[key].append(dict(reward=0.0, signals={"no_match": True}))
                        continue
                    if read(dst / "motion.json")["weights"] != sample["weights"]:
                        raise ValueError("wrong candidate")
                    jobs.append((dst, base / "input" / src[key]["src"] / "rgb_0000.png"))
                    targets.append(key)
            for key, row in zip(targets, pool.map(score_one, jobs), strict=True):
                scores[key].append(row)
            checks.append(scores)
            count += len(jobs)
        final, stats = select(maps[0], selected, checks)
        for step in range(1, checks_config["budget"] + 1):
            uncertain = [x["primitive"] for x in stats["choices"] if min(x["evidence"]) < 0.8]
            if not uncertain:
                break
            for key in uncertain:
                if not all(key in m for m in maps):
                    continue
                old = [
                    dict(weights=selected[key][r["index"]]["weights"], reward=r["confidence"])
                    for r in stats["candidates"]
                    if r["primitive"] == key
                ]
                weights = proposals(
                    maps[0][key]["features"], checks_config["count"], checks_config["seed"] + step, old
                )
                jobs = []
                for j, coeff in enumerate(weights):
                    for src, base in zip(maps, views, strict=True):
                        dst = base / f"refine_{step:02d}" / key / f"{j:03d}"
                        if read(dst / "motion.json")["weights"] != coeff:
                            raise ValueError("refinement mismatch")
                        jobs.append((dst, base / "input" / src[key]["src"] / "rgb_0000.png"))
                count += len(jobs)
                output = list(pool.map(score_one, jobs))
                for j, coeff in enumerate(weights):
                    rows = output[j * 3 : j * 3 + 3]
                    selected[key].append(
                        dict(weights=coeff, trial=f"refine_{step:02d}/{key}/{j:03d}", **rows[0])
                    )
                    for result, row in zip(checks, rows[1:], strict=True):
                        result[key].append(row)
            final, stats = select(maps[0], selected, checks)
    return dict(
        exact=True,
        tries=count,
        sensor_packets=reconstruct,
        history_ids=ids,
        libraries=dict(round1=sha(early), frozen=sha(final)),
    )


def practice(root, workers):
    meta = read(root / "freeze/selection.json")
    config = {k: meta[k] for k in ("budget", "count", "seed")}
    rounds = len(list((root / "train").glob("round_*/history.json")))
    with TemporaryDirectory(dir=root) as name:
        tmp = Path(name)
        stage_practice(root, tmp)
        results = rebuild(tmp, rounds, config, workers)
    if results["libraries"] != read(root / "freeze/manifest.json")["libraries"]:
        raise ValueError("memory changed")
    for j, digest in enumerate(results["history_ids"], 1):
        if digest != sha(read(root / f"train/round_{j:02d}/history.json")):
            raise ValueError("history changed")
    save(root / "proof" / "practice.json", results)
    print(results, flush=True)


def rerun(job):
    src, folder, memory = job
    task = folder.parent.name
    f = src / "vision" / task / "features.json"
    error = None
    try:
        if not f.exists():
            raise ValueError("ungrounded")
        features, weights, _ = decide(
            read(f), read(src / "input" / task / "observation.json")["instruction"], memory
        )
    except ValueError as exc:
        features, weights = [], {}
        error = str(exc)
    result = replay(folder, features, weights)
    return dict(**result, standby=error is not None)


def commands(root, workers):
    sealed = read(root / "evaluation/sealed.json")
    origin = root.parent if (root / "protocol.json").exists() else root
    libs = {k: read(origin / "freeze" / (k + ".json")) for k in ("frozen", "round1")}
    libs["first"] = None
    rows = {}
    with TemporaryDirectory(dir=root) as name:
        tmp = Path(name)
        todo = []
        for rel in sealed["trials"]:
            folder = root / rel
            pose = folder.parents[1].name
            if not (tmp / pose / "input").exists():
                stage_input(root / ("train" if pose == "home" else pose), tmp / pose)
                validate_sweep(tmp / pose)
            mirror(folder, tmp / rel, ["sensed.npz", "encoders.npz"])
            todo.append((tmp / pose, tmp / rel, libs[folder.name]))
        with ProcessPoolExecutor(workers) as pool:
            for rel, item in zip(sealed["trials"], pool.map(rerun, todo), strict=True):
                rows[rel] = item
    summary = {k: sum(row[k] for row in rows.values()) for k in ["ticks", "body_targets", "finger_targets"]}
    save(root / "proof" / "commands.json", dict(exact=True, episodes=len(rows), **summary, cases=rows))
    print("exact", len(rows), summary)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--workers", type=int, default=12)
    a.add_argument("--mode", choices=["practice", "commands", "both"], default="both")
    opt = a.parse_args()
    if opt.mode != "commands":
        practice(opt.root, opt.workers)
    if opt.mode != "practice":
        commands(opt.root, opt.workers)


if __name__ == "__main__":
    main()
