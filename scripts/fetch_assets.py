"""Get the public PartyMimic RP1 sparse policy and robot at a pinned revision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

BASE = Path(__file__).resolve().parents[1]
DEST = BASE / "vendor" / "partymimic"
tree = json.loads((BASE / "references" / "party_tree.json").read_text())
files = {x["path"]: x for x in tree["tree"] if x["type"] == "blob"}
source = f"https://raw.githubusercontent.com/Roboparty/PartyMimic/{tree['sha']}/"
required = [
    "checkpoints/rp1_dh116s.onnx",
    "checkpoints/rp1_dh116s.yaml",
    "assets/rp1_dh116s/mjcf/rp1_dh116s.xml",
    "assets/rp1_dh116s/urdf/rp1_dh116s.urdf",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
]
docs = [
    "tools/export_deploy_onnx.py",
    "tools/deploy_yaml.py",
    "tools/sim2real.patch",
    "tools/sim2sim_video.py",
    "tools/play_onnx.py",
]
meshes = [k for k in files if k.startswith("assets/rp1_dh116s/meshes/")]


def valid(f, meta):
    if not f.exists() or f.stat().st_size != meta["size"]:
        return False
    return hashlib.sha1(f"blob {meta['size']}\0".encode() + f.read_bytes()).hexdigest() == meta["sha"]


def get(key):
    f = DEST / key
    meta = files[key]
    if valid(f, meta):
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    part = f.with_suffix(f.suffix + ".part")
    start = time.monotonic()
    for n in range(16):
        try:
            if valid(part, meta):
                break
            count = part.stat().st_size if part.exists() and part.stat().st_size < meta["size"] else 0
            req = urllib.request.Request(
                source + key, headers={"Range": f"bytes={count}-"} if count else {}
            )
            with urllib.request.urlopen(req, timeout=80) as r:
                with part.open("ab" if r.status == 206 and count else "wb") as out:
                    for block in iter(lambda: r.read(64 * 1024), b""):
                        out.write(block)
            if valid(part, meta):
                break
            raise ValueError("incomplete download or git blob mismatch")
        except Exception as e:
            print("retry", key, e, flush=True)
            if n == 15:
                raise
            time.sleep(min(8, 0.75 * (n + 1)))
    part.replace(f)
    print(f"{key} {f.stat().st_size:,} bytes in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meshes", action="store_true", help="also get optional detailed render meshes")
    p.add_argument("--docs", action="store_true", help="also inspect upstream deploy code")
    p.add_argument("--mesh-only", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    keys = (
        ([] if args.mesh_only else required)
        + (docs if args.docs else [])
        + (meshes if args.meshes or args.mesh_only else [])
    )
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(get, keys))
    print("Verified", len(keys), "public blobs at", tree["sha"])
