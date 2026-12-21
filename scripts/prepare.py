"""Fetch pinned project inputs or import them from another local checkout, verifying SHA-256."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "references/assets.lock.json").read_text())
GITHUB = "https://raw.githubusercontent.com/"
HF = "https://huggingface.co/datasets/"
SOURCES = {
    "vendor/partymimic/": GITHUB + "Roboparty/PartyMimic/b8836053acb2f096477b896dd5231e498f073aa9/",
    "vendor/linker-sim-assets/": GITHUB
    + "linker-bot/linker-sim-assets/139eb74022e58d80b4ddc325cc9a623806a90933/",
    "vendor/linker_motor/": GITHUB
    + "linker-bot/linker-sim-mujoco/8e4a8ec21e470c2d3d90d06e5908a37a1f2fcbbd/",
    "references/g1/unitree_ros/": GITHUB
    + "unitreerobotics/unitree_ros/743b282fe037feace1e4a4b7e3439fbbdb16c4b6/",
    "vendor/LocoMan/eval/": GITHUB
    + "LocoManBench/LocoMan/6eb3f666992978ed4158fe49e01f87dd30ae298c/eval/",
    "vendor/LocoMan/": HF + "Zhutengjie/LocoMan/resolve/377fa5782ca769faf53ee9c7a753e225395c9df7/",
}
WHEEL = (
    "https://files.pythonhosted.org/packages/79/94/af6f1aab987675670e11a09862fed90a3258a10f1b51c149cec39ba427a4/mjlab-1.6.0-py3-none-any.whl",
    "03d003854e2f44c48330c6dcf4c2253ff7641bb569747846825a21b9efa8540b",
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def destination(name):
    dst = (ROOT / name).resolve()
    if not dst.is_relative_to(ROOT):
        raise ValueError(f"inputs must stay in this checkout: {name}")
    return dst


def source(name):
    if name.startswith("checkpoints/"):
        raise FileNotFoundError(f"{name} is locally trained. Use --mirror or train a new checkpoint.")
    if name.startswith("vendor/mjlab_g1/"):
        raise ValueError("Load G1 assets from the pinned wheel")
    for base, url in SOURCES.items():
        if name.startswith(base):
            suffix = name[len(base) :]
            if name == "vendor/linker_motor/motor_v2.py":
                suffix = "tests/reference/" + suffix
            return url + urllib.parse.quote(suffix)
    if name.endswith(".bin.gz"):
        return (
            HF
            + "Arson09/sparsetobody-web-assets/resolve/720bfc6fdae2362b1d8f7ae558c73398687cec3b/demos/"
            + Path(name).name
        )
    names = {
        "references/box.json": "part2a_squat_box.json",
        "references/sparse6d.json": "part1_sparse6d.json",
    }
    if name in names:
        return (
            GITHUB
            + "chongyang-99/SparseToBody/51eb89f65d6b442608c3ff610aad4d13c9b3e15c/demos/data/"
            + names[name]
        )
    raise ValueError("unknown public source " + name)


def fetch(url, path):
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            return
        except OSError:
            if i == 3:
                raise
            time.sleep(1 + i)


def ensure(name, expected, *, mirror=None, check=False, mjlab=None, url=None):
    dst = destination(name)
    if dst.is_file():
        if digest(dst) == expected:
            return
        raise FileExistsError(f"input differs from manifest, refusing to overwrite {name}")
    if check:
        raise FileNotFoundError(name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        part = Path(tmp) / "input"
        if mirror is not None:
            src = (mirror / name).resolve()
            if not src.is_relative_to(mirror):
                raise ValueError("source escapes mirror")
            shutil.copyfile(src, part)
        elif name.startswith("vendor/mjlab_g1/"):
            rel = name.removeprefix("vendor/mjlab_g1/")
            member = "mjlab/asset_zoo/robots/unitree_g1/" + rel
            if rel == "LICENSE":
                member = "mjlab-1.6.0.dist-info/licenses/LICENSE"
            with zipfile.ZipFile(mjlab) as z:
                part.write_bytes(z.read(member))
        else:
            fetch(url or source(name), part)
        if digest(part) != expected:
            raise ValueError("SHA-256 mismatch for " + name)
        part.replace(dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", choices=sorted(MANIFEST))
    p.add_argument("--check", action="store_true", help="verify only, no download")
    p.add_argument("--mirror", type=Path, help="local input tree with the same relative paths")
    p.add_argument("--jobs", type=int, default=6)
    opt = p.parse_args()
    mirror = opt.mirror.resolve() if opt.mirror else None
    wheel = ".local/cache/mjlab-1.6.0-py3-none-any.whl"
    if (
        "g1" in opt.groups
        and not mirror
        and not opt.check
        and any(not destination(k).exists() for k in MANIFEST["g1"] if k.startswith("vendor/mjlab_g1/"))
    ):
        ensure(wheel, WHEEL[1], url=WHEEL[0])

    def prepare(pair):
        ensure(*pair, mirror=mirror, check=opt.check, mjlab=ROOT / wheel)

    for group in opt.groups:
        entries = MANIFEST[group]
        with ThreadPoolExecutor(max_workers=opt.jobs) as pool:
            list(pool.map(prepare, entries.items()))
        print(group, len(entries), "files verified", flush=True)


if __name__ == "__main__":
    main()
