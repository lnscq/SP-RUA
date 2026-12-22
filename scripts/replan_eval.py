"""One live controller run per training condition. Optionally bind the prefix to an earlier 8B run."""

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from s2b.agent import ask as live_ask
from s2b.agent import save
from s2b.experience import resets
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read
from scripts.subgoal_eval import schedule, sources
from scripts.subgoal_live import STORE, run
from scripts.subgoal_shared import cached


def jobs(split):
    if split == "validation":
        return [row for row in schedule() if row["suite"] == "long"]
    if split != "dev":
        raise ValueError("only training resets")
    return [
        {"case": f"{i:06d}", "id": i, "suite": "long", "offset": [0.0, 0.0], "task": key}
        for key, group in sorted(resets.index().items())
        if key.startswith("Long-Horizon-Execution/")
        for i in group["dev"]
    ]


def prefix(folder):
    """Index only sensor requests through the first decision to rescan, never its outcome."""
    manifest = read(folder / "complete.json")["hashes"]
    history = read(folder / "plan/agent/timeline.json")
    upto = next((i for i, e in enumerate(history) if e["executed"] == "rescan"), len(history) - 1)
    paths = ["plan/baseline/", "plan/semantic/"]
    paths += [f"plan/agent/{j:02d}_{e['tick']:04d}/" for j, e in enumerate(history[: upto + 1])]
    return {name: key for name, key in manifest.items() if name.startswith(tuple(paths))}


def checked_prefix(source, out, hashes):
    """Injection is confined to the test fixture. The controller sees only model replies."""
    opening, used = cached(source, out, hashes)

    def ask(prompt, observation, image, folder, seed=23, *, schema=None):
        path = folder.relative_to(out)
        if path.parts[0] in ("baseline", "semantic"):
            return opening(prompt, observation, image, folder, seed, schema=schema)
        if str(Path("plan") / path / "request.json") not in hashes:
            return live_ask(prompt, observation, image, folder, seed, schema=schema)
        if path.parts[0] != "agent" or path in used or len(path.parts) != 2:
            raise RuntimeError("unexpected prefix request")
        old = source / path
        for name in ("response.json", "request.json", "raw.txt", "camera.png"):
            if checksum(old / name) != hashes[str(Path("plan") / path / name)]:
                raise RuntimeError(f"changed prefix {path}/{name}")
        expected = {
            "model": "local-vlm",
            "seed": seed,
            "temperature": 0,
            "max_tokens": 1500,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            },
            "system": prompt,
            "observation": observation,
            "image": image.name,
        }
        if (
            expected != read(old / "request.json")
            or image.read_bytes() != (old / "camera.png").read_bytes()
        ):
            raise RuntimeError(f"changed camera, prompt or choices at {path}")
        used.add(path)
        save(folder / "request.json", expected)
        for name in ("raw.txt", "response.json"):
            shutil.copyfile(old / name, folder / name)
        return json.loads((folder / "raw.txt").read_text())

    return ask, used


def lock(dest, rows, comparison):
    policy = sources("agent")
    for f in [
        ROOT / "scripts/replan_eval.py",
        ROOT / "scripts/subgoal_shared.py",
        *sorted((ROOT / "s2b/replan").glob("*.py")),
    ]:
        policy[str(f.relative_to(ROOT))] = checksum(f)
    meta = {"split": "training", "jobs": rows, "sources": policy, "base": None, "prefixes": {}}
    if comparison:
        meta["base"] = str(comparison.relative_to(STORE))
        for row in rows:
            src = comparison / (row["case"] + "_agent")
            meta["prefixes"][row["case"]] = prefix(src)
    file = dest / "manifest.json"
    if file.exists():
        if read(file) != meta:
            raise RuntimeError("frozen source, input or schedule has changed")
    else:
        save(file, meta)
    return meta, sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


def one(dest, source, row, manifest, key, port):
    out = dest / (row["case"] + "_repair")
    stamp = {"hash": key, "row": row}
    if out.exists():
        if (out / "complete.json").is_file() and read(out / "run_lock.json") == stamp:
            return
        raise ValueError(f"incomplete or foreign run {out}")
    if source:
        old = source / (row["case"] + "_agent")
        hashes = manifest["prefixes"][row["case"]]
        ask, used = checked_prefix(old / "plan", out / "plan", hashes)
        with patch("s2b.rua.client.ask", ask), patch("s2b.onboard.intent.ask", ask):
            run(row["id"], out, "repair", row["offset"], port)
        if len(used) != sum(p.endswith("/request.json") for p in hashes):
            raise RuntimeError("prefix did not match")
        if read(old / "plan/decision.json") != read(out / "plan/decision.json"):
            raise RuntimeError("different opening")
    else:
        run(row["id"], out, "repair", row["offset"], port)
    save(out / "run_lock.json", stamp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--split", choices=("dev", "validation"), default="dev")
    p.add_argument("--source", help="optional matched prefix root")
    p.add_argument("--port", type=int, default=18880)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--ids", type=int, nargs="+", help="subset for development only")
    p.add_argument("--freeze-only", action="store_true")
    args = p.parse_args()
    dest = STORE / args.group
    source = STORE / args.source if args.source else None
    rows = jobs(args.split)
    if args.ids:
        if args.split != "dev" or not set(args.ids) <= {row["id"] for row in rows}:
            p.error("only development episodes may be selected")
        rows = [next(row for row in rows if row["id"] == i) for i in dict.fromkeys(args.ids)]
    if any(not f.resolve().is_relative_to(STORE.resolve()) for f in (dest, source) if f):
        p.error("path outside training area")
    if not 0 <= args.shard < args.shards:
        p.error("invalid shard")
    meta, key = lock(dest, rows, source)
    print("locked", key, "episodes", len(rows), flush=True)
    if args.freeze_only:
        return
    for row in rows[args.shard :: args.shards]:
        one(dest, source, row, meta, key, args.port)


if __name__ == "__main__":
    main()
