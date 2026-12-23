"""One fresh 36 x 20 LocoMan-Base Pass@1 with the validated feedback controller."""

import argparse
import fcntl
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.model import DT, ROOT
from s2b.onboard.memory import validate
from s2b.onboard.reflect import read
from s2b.rua import backend
from scripts import experience_live as live
from scripts import experience_rua as rua
from scripts.duel_policy import ARMS, model
from scripts.run_continuation import BASE, Adaptive

RUN = BASE / "rua720"
REFERENCE = BASE / "val_feedback" / "manifest.json"
PORTS = list(range(18930, 18938))
MODEL_DIR = ROOT.parent / ".local/agent"
MODE = "feedback"
batch = rua.batch


def sources():
    ref = read(REFERENCE)
    if ref["variant"] != MODE or ref["model"] != read(rua.RUN / "manifest.json")["model"]:
        raise ValueError("different validation controller or VLM")
    paths = [ROOT / name for name in ref["sources"]]
    actual = {str(p.relative_to(ROOT)): checksum(p) for p in paths}
    if actual != ref["sources"]:
        raise ValueError("controller differs from the validated snapshot")
    for p in (Path(__file__).resolve(), ROOT / "scripts/continuation_servers.sh"):
        actual[str(p.relative_to(ROOT))] = checksum(p)
    return actual


def preflight():
    if rua.load()[0] is not live.official:
        raise ValueError("wrong upstream loop")
    ref = read(rua.RUN / "manifest.json")
    rows = read(rua.RUN / "schedule.json")
    files = sources()
    if (
        ref["official_revision"] != rua.UPSTREAM["revision"]
        or rua.valid_schedule(rows) != ref["timeouts_sha256"]
        or batch.versions() != ref["versions"]
        or batch.assets(rua.RUN) != ref["assets"]
        or any(files.get(k) != v for k, v in ref["sources"].items())
        or ref["attempts"] != 1
    ):
        raise ValueError("changed benchmark, assets or scheduler")
    return ref, files


def freeze(root):
    ref, files = preflight()
    root.mkdir(parents=True, exist_ok=False)
    for key in ref["assets"]:
        dst = root / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rua.RUN / key, dst)
    for key, digest in files.items():
        dst = root / "source" / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / key, dst)
        if checksum(dst) != digest:
            raise ValueError(f"snapshot changed {key}")
    ref.update(
        name=rua.PREFIX + ", feedback, live Qwen3-VL-8B",
        created=batch.utc(),
        sources=files,
        code=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        policy_revision=read(REFERENCE)["git"],
        reference_manifest=checksum(rua.RUN / "manifest.json"),
        validation_manifest=checksum(REFERENCE),
        variant=MODE,
        arm="qwen",
        treatment="Every decision live. One uninterrupted attempt per start, no prior replies or outcomes.",
    )
    batch.atomic(root / "manifest.json", ref)
    with patch.object(rua, "sources", sources):
        rua.locked(root)
    print("Frozen", checksum(root / "manifest.json"), flush=True)


def condition(root):
    return {
        "arm": "qwen",
        "label": ARMS["qwen"],
        "mode": MODE,
        "split": "locoman",
        "training_only": False,
        "offset_m": [0, 0],
        "live_from_start": True,
        "manifest": checksum(root / "manifest.json"),
    }


def one(root, row, port):
    dst = batch.folder(root, row)
    if dst.exists():
        raise FileExistsError(dst)
    spec = backend.setup(row["task"], row["scene"])
    if spec["locoman"] != {k: v for k, v in row.items() if k not in ("id", "development_overlap")}:
        raise ValueError("wrong reset")
    limit = live.physics.integer_steps(row["seconds"], DT, "timeout")

    def controller(*args):
        save(dst / "condition.json", condition(root))
        return Adaptive(*args, limit=limit, mode=MODE, variant=MODE)

    with model("qwen"), patch.object(live, "Control", controller):
        live.run(spec, dst, validate(read(root / "relative.json")), root / "bank", port)
    return rua.verify(root, row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["check", "start", "control", "summary"])
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    if args.stage == "check":
        ref, files = preflight()
        rua.endpoints(rua.RUN, PORTS, MODEL_DIR)
        print("Validated", ref["task_count"], ref["scene_count"], len(files), "sources")
        return
    if args.stage == "start":
        freeze(RUN)
    # Reuse the single-attempt guard, seals and upstream metrics without changing
    # the old evaluator, its frozen input library or the training-only launcher.
    with (
        (RUN / ".lock").open("a") as lock,
        patch.object(rua, "sources", sources),
        patch.object(rua, "one", one),
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "summary":
            rua.summarize(RUN)
        else:
            rua.control(RUN, args.workers, PORTS, MODEL_DIR)


if __name__ == "__main__":
    main()
