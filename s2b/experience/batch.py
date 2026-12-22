"""Run the Base scheduler unchanged with the new policy and extended source lock."""

import subprocess

from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.rua import batch

from . import episode
from .resets import ROOT2

_base_sources = batch.sources


def sources():
    paths = [
        *sorted((ROOT / "s2b/experience").glob("*.py")),
        ROOT / "scripts/experience_audit.py",
        ROOT / "s2b/rua/reference.py",
        ROOT / "s2b/rua/score.py",
        ROOT / "scripts/check_rua_world.py",
    ]
    return {**_base_sources(), **{str(p.relative_to(ROOT)): checksum(p) for p in paths}}


batch.sources = sources
batch.episode = episode
batch.DEFAULT = ROOT2 / "pass1"

if __name__ == "__main__":
    import sys

    if "--root" not in sys.argv or "--training" not in sys.argv or "--relative" not in sys.argv:
        raise SystemExit("V2 requires explicit --root, --training and --relative paths")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    batch.GIT_REV = git.stdout.strip() if git.returncode == 0 else "source hashes in manifest"
    batch.main()
