"""Download official paired Linker O6 assets and optional G1 motion data."""

import argparse, hashlib, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fetch(arg):
    base, target, obj = arg
    p = obj["path"]
    out = target / (Path(p).name if "oid" in obj else p)
    out.parent.mkdir(exist_ok=True, parents=True)
    checksum = obj.get("sha", obj.get("oid"))

    def ok(b):
        return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == checksum

    if out.is_file() and ok(out.read_bytes()):
        return
    for i in range(18):
        try:
            with urllib.request.urlopen(base + p, timeout=90) as r:
                blob = r.read()
            if not ok(blob):
                raise ValueError("size or git hash mismatch")
            out.write_bytes(blob)
            print("verified", p, len(blob), flush=True)
            return
        except (ValueError, OSError):
            if i == 17:
                raise
            time.sleep(min(0.5 * (i + 1), 6))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--lafan", action="store_true")
    flags = args.parse_args()
    tree = json.loads((ROOT / "references/g1/hand_assets.json").read_text())
    url = "https://raw.githubusercontent.com/linker-bot/linker-sim-assets/" + tree["sha"] + "/"
    tasks = [
        (url, ROOT / "vendor/linker-sim-assets", e)
        for e in tree["tree"]
        if e["type"] == "blob"
        and (
            e["path"].startswith("hands/o6/")
            or e["path"] in ("LICENSE", "README.md", "MOUNTS.md", "docs/asset-reference.md")
        )
    ]
    tasks.sort(key=lambda t: ".xml" not in t[2]["path"])
    if flags.lafan:
        hf = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/"
        tasks = [
            (hf, ROOT / "data/g1/lafan", e)
            for e in json.loads((ROOT / "references/g1/lafan.json").read_text())
        ] + tasks
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(fetch, tasks))
    print(len(tasks), "files verified")
