"""Download only LocoMan-Base simulation scenes and their assets at a fixed dataset revision."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import local
from xml.etree import ElementTree

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "vendor/LocoMan"
KEY = "data/eval_tasks_six_categories"
REV = "377fa5782ca769faf53ee9c7a753e225395c9df7"
URL = "https://huggingface.co/datasets/Zhutengjie/LocoMan/resolve/" + REV + "/"
thread = local()


def validate(path, meta):
    if not path.is_file():
        return False
    if meta:
        if path.stat().st_size != meta["bytes"]:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    if path.suffix == ".xml":
        return ElementTree.parse(path).getroot().tag == "mujoco"
    if path.suffix == ".json":
        return bool(json.loads(path.read_text()))
    return path.stat().st_size > 0


def fetch(name, meta=None):
    path = (DEST / name).resolve()
    if not path.is_relative_to(DEST):
        raise ValueError("invalid asset")
    if validate(path, meta):
        return 0
    if path.exists():
        raise ValueError(f"local copy differs: {name}")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(".fetch-" + path.name)
    if not hasattr(thread, "sess"):
        thread.sess = requests.Session()
    for i in range(6):
        try:
            with thread.sess.get(URL + name, timeout=(15, 90), stream=True) as response:
                if response.status_code == 429:
                    time.sleep(int(response.headers.get("Retry-After", "60")))
                    continue
                response.raise_for_status()
                with tmp.open("wb") as stream:
                    for data in response.iter_content(512 * 1024):
                        stream.write(data)
            if not validate(tmp, meta):
                raise ValueError("wrong checksum or invalid content")
            size = tmp.stat().st_size
            tmp.replace(path)
            return size
        except Exception as exc:
            if i == 5:
                raise OSError(f"{name} {type(exc).__name__}") from None
            time.sleep(2**i)
    raise OSError("rate limited")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    for p in [
        "task_manifest.json",
        "task_profiles.json",
        "eval_timeouts.json",
        "asset_manifest.json",
        "task_language_annotations.txt",
    ]:
        fetch(f"{KEY}/{p}")
    catalog = json.loads((DEST / KEY / "task_profiles.json").read_text())
    assets = json.loads((DEST / KEY / "asset_manifest.json").read_text())
    tasks = list(catalog)
    jobs = {f"{KEY}/{task}/camera.json": None for task in tasks}
    for j in range(20):
        for task in tasks:
            jobs[f"{KEY}/{task}/scene_{j:02d}/scene_43dof.xml"] = None
    jobs.update(assets)
    if len(tasks) != 36:
        raise ValueError("unexpected task count")
    total = 0
    errors = []
    with ThreadPoolExecutor(args.workers) as pool:
        pending = {pool.submit(fetch, k, v): k for k, v in jobs.items()}
        for i, result in enumerate(as_completed(pending), 1):
            try:
                total += result.result()
            except Exception:
                errors.append(pending[result])
                if len(errors) <= 16:
                    print("failed", pending[result], flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(i, len(jobs), total, "bytes", len(errors), "errors", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} missing, retry to resume")


if __name__ == "__main__":
    main()
