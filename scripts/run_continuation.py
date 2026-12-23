"""Run one frozen, training-only batch with the unchanged upstream synchronous evaluator."""

import argparse
import json
import shutil
import subprocess
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from s2b.agent import save
from s2b.experience import resets
from s2b.locoman.freeze import checksum
from s2b.model import DT, ROOT
from s2b.onboard.memory import validate
from s2b.onboard.reflect import read
from s2b.rua import client
from scripts import experience_live as live
from scripts import experience_rua as rua
from scripts.codex_vision import OPENING
from scripts.duel_policy import model
from scripts.locoman_duel import sources
from scripts.subgoal_live import LOCK, STORE, Equipment, Interactive
from scripts.subgoal_report import check_observation

BASE = STORE / "continuation"
VARIANTS = (
    "repair",
    "local",
    "select",
    "learned",
    "servo",
    "access",
    "coupled",
    "reach",
    "guard",
    "loaded",
    "feedback",
)


def child(name):
    path = (BASE / name).resolve()
    if not path.is_relative_to(BASE.resolve()) or path == BASE.resolve():
        raise ValueError("outside the continuation experiment")
    return path


def schedule(split, ids, folds, offset, start=(0.0, 0.0, 0.0)):
    import math

    if split not in ("train", "dev", "validation") or (ids and len(set(ids)) != len(ids)):
        raise ValueError("invalid split or repeated reset")
    if len(offset) != 2 or not all(math.isfinite(v) for v in offset) or math.hypot(*offset) > 0.12:
        raise ValueError("invalid object perturbation")
    if (
        len(start) != 3
        or not all(math.isfinite(t) for t in start)
        or math.hypot(*start[:2]) > 0.12
        or abs(start[2]) > 0.25
    ):
        raise ValueError("invalid training pose perturbation")
    rows = []
    for j in folds:
        if not 0 <= j < (6 if split == "train" else 3):
            raise ValueError("invalid fold")
        for key, group in sorted(resets.index().items()):
            i = group[split][j]
            if not ids or i in ids:
                rows.append(
                    {
                        "id": i,
                        "task": key,
                        "split": split,
                        "offset": list(offset),
                        "start_delta": list(start),
                    }
                )
    if (
        not rows
        or len({r["id"] for r in rows}) != len(rows)
        or (ids and {r["id"] for r in rows} != set(ids))
    ):
        raise ValueError("unavailable or duplicate dev/validation reset")
    return rows


@contextmanager
def responses(folder, source, *, replay=False):
    """Reuse only byte-matched, identical requests until the first divergence. Never supply future data."""
    matched = []
    live_calls = []
    with model("qwen"):
        fresh = client.ask
        lock = read(source / "complete.json")["hashes"] if source else {}

        def dispatch(prompt, state, image, dest, seed=23, *, schema=None):
            check_observation(state)
            rel = dest.relative_to(folder)
            if source and not live_calls:
                prior = source / rel
                names = ("request.json", "response.json", "raw.txt", image.name)
                available = all(str(rel / n) in lock for n in names)
                if available:
                    for name in names:
                        if checksum(prior / name) != lock[str(rel / name)]:
                            raise RuntimeError("changed recorded question or response")
                    req = read(prior / "request.json")
                    expected = {
                        "model": "local-vlm",
                        "seed": seed,
                        "temperature": 0,
                        "max_tokens": 1500,
                        "system": prompt,
                        "observation": state,
                        "image": image.name,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "answer", "strict": True, "schema": schema or OPENING},
                        },
                    }
                    if req == expected and checksum(image) == checksum(prior / image.name):
                        raw = (prior / "raw.txt").read_text()
                        if raw != read(prior / "response.json")["choices"][0]["message"]["content"]:
                            raise RuntimeError("reply mismatch")
                        matched.append(str(rel))
                        for name in names[:3]:
                            shutil.copyfile(prior / name, dest / name)
                        return json.loads(raw)
            if replay:
                raise AssertionError(f"different replay request {rel}")
            live_calls.append(str(rel))
            return fresh(prompt, state, image, dest, seed, schema=schema)

        with patch("s2b.rua.client.ask", dispatch), patch("s2b.onboard.intent.ask", dispatch):
            yield {"shared": matched, "live": live_calls}


class Adaptive(Interactive):
    """Use the original scanner, 50 Hz sensor interface, tracker, and post-scan action transport."""

    def __init__(self, *args, variant, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = variant

    def infer(self, observation):
        if self.tick != self.nscan - 1:
            return super().infer(observation)
        from continuation.supervisor import AdaptiveSupervisor

        token = BaseControl.infer(self, observation)
        self.runner = AdaptiveSupervisor(
            self.runner,
            self.decision,
            self.packet,
            self.dest,
            self.bank,
            self.memory,
            self.nscan,
            self.limit,
            variant=self.variant,
            start_pose=self.ctrl.odom.poses.copy(),
        )
        return token


# Keep the pre-injection class available when Control acts as a factory.
BaseControl = live.Control


def run_one(root, row, variant, port, source):
    folder = root / f"{row['id']:06d}"
    prior = source / f"{row['id']:06d}" if source else None
    spec = resets.setup(row["id"], row["start_delta"] if any(row["start_delta"]) else None)
    loc = spec["locoman"]
    if loc["task"] != row["task"] or not loc["scene"].startswith("demo_"):
        raise ValueError("unexpected training scene")
    if prior:
        old = read(prior / "condition.json")
        if (
            old["offset_m"] != row["offset"]
            or old["split"] != row["split"]
            or not old["training_only"]
            or old.get("start_delta", [0.0, 0.0, 0.0]) != row["start_delta"]
        ):
            raise ValueError("different training condition")
    limit = live.physics.integer_steps(loc["seconds"], DT, "timeout")

    def build(*args):
        save(
            folder / "condition.json",
            {
                "mode": variant,
                "training_only": True,
                "split": row["split"],
                "offset_m": row["offset"],
                "start_delta": row["start_delta"],
                "source": str(prior.relative_to(BASE)) if prior else None,
                "label": "Qwen3-VL-8B",
            },
        )
        if variant == "repair":
            return Interactive(*args, limit=limit, mode="repair")
        return Adaptive(*args, limit=limit, mode=variant, variant=variant)

    def equipment(w):
        return Equipment(w, row["offset"])

    with (
        responses(folder, prior) as log,
        patch.object(live, "Control", build),
        patch.object(live, "G1", equipment),
    ):
        meta = live.run(
            spec, folder, validate(read(LOCK / "relative.json")), LOCK / "bank", port, practice=True
        )
    r = read(folder / "result.json")
    if prior:
        old = read(prior / "complete.json")["hashes"]
        init = [
            p
            for p in meta["hashes"]
            if p.startswith("input/rgb_")
            or p in ("environment.json", "input/calibration.json", "input/observation.json")
        ]
        if (
            len(init) != 6
            or any(old[k] != meta["hashes"][k] for k in init)
            or "plan/baseline" not in log["shared"]
        ):
            raise ValueError("unmatched opening")
    save(folder / "requests.json", log)
    return {
        "seal": checksum(folder / "complete.json"),
        "status": r["status"],
        "reason": r["reason"],
        "atomic": r["completed_atomic_steps"],
        "total": r["total_atomic_steps"],
        "steps": r["control_steps"],
        "elapsed": meta["elapsed_s"],
        "program": r["program"],
        "shared": len(log["shared"]),
        "live": len(log["live"]),
    }


def launch(a):
    folds = a.folds if a.folds is not None else list(range(6 if a.split == "train" else 3))
    rows = schedule(a.split, a.ids, folds, a.offset, a.start)
    if a.variant != "repair":
        from continuation import supervisor

        assert supervisor.AdaptiveSupervisor
    source = child(a.base) if a.base else None
    if source:
        old = read(source / "status.json")
        if old["errors"] or old["completed"] != old["planned"]:
            raise ValueError("incomplete paired reference")
        for r in rows:
            seal = old["episodes"].get(str(r["id"]), {}).get("seal")
            if not seal or checksum(source / f"{r['id']:06d}" / "complete.json") != seal:
                raise ValueError("missing or modified paired reset")
        if any(not (source / f"{r['id']:06d}" / "complete.json").is_file() for r in rows):
            raise ValueError("missing input reset")
    root = child(a.name)
    if root.exists():
        raise FileExistsError(root)
    if (
        rua.batch.versions() != read(LOCK / "manifest.json")["versions"]
        or rua.batch.assets(LOCK) != read(LOCK / "manifest.json")["assets"]
    ):
        raise ValueError("changed environment or experience")
    ports = [18930 + j for j in range(8)]
    rua.endpoints(LOCK, ports, ROOT.parent / ".local/agent")
    extra = [Path(__file__).resolve()]
    if a.variant != "repair":
        extra.extend(sorted((ROOT / "continuation").glob("*.py")))
        extra.extend(sorted((ROOT / "continuation").glob("*.json")))
    if a.variant == "learned":
        extra.append(ROOT / "continuation/effect.npz")
    hashes = {**sources(), **{str(p.relative_to(ROOT)): checksum(p) for p in extra}}
    root.mkdir(parents=True)
    for p in extra:
        dst = root / "source" / p.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
    save(
        root / "manifest.json",
        {
            "created": rua.batch.utc(),
            "variant": a.variant,
            "training_only": True,
            "rows": rows,
            "sources": hashes,
            "model": read(LOCK / "manifest.json")["model"],
            "reference": a.base,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    started = time.monotonic()
    errors, checks = {}, {}

    def update():
        rua.batch.atomic(
            root / "status.json",
            {
                "updated": rua.batch.utc(),
                "seconds": round(time.monotonic() - started, 1),
                "planned": len(rows),
                "completed": len(checks),
                "counts": Counter(c["status"] for c in checks.values()),
                "errors": errors,
                "episodes": checks,
            },
        )

    update()
    with ProcessPoolExecutor(a.workers) as pool:
        work = {
            pool.submit(run_one, root, r, a.variant, ports[j % len(ports)], source): r["id"]
            for j, r in enumerate(rows)
        }
        for job in as_completed(work):
            i = work[job]
            try:
                checks[i] = job.result()
                print(len(checks), i, checks[i], flush=True)
            except Exception:  # noqa: BLE001 - archive every worker failure in the batch report.
                errors[i] = traceback.format_exc()
                print("ERROR", i, errors[i], flush=True)
            update()
    if errors:
        raise RuntimeError("see status.json, no trial retries")
    episodes = [read(root / f"{r['id']:06d}" / "result.json") for r in rows]
    report = live.metrics.build_summary(episodes, len(rows))
    rua.batch.atomic(root / "training_summary.json", report)
    print("TRAINING ONLY", live.metrics.format_summary(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--variant", choices=VARIANTS, default="repair")
    p.add_argument("--base")
    p.add_argument("--split", choices=("train", "dev", "validation"), default="dev")
    p.add_argument("--ids", nargs="+", type=int)
    p.add_argument("--folds", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--offset", type=float, nargs=2, default=[0.0, 0.0])
    p.add_argument(
        "--start",
        type=float,
        nargs=3,
        metavar=("DX", "DY", "YAW_RAD"),
        default=(0.0, 0.0, 0.0),
        help="training only, change robot initial pose in its original local frame",
    )
    launch(p.parse_args())
