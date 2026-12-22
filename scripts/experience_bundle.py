"""Package frozen deployment artifacts and an offline, read-only Markdown/video review."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from s2b.experience.resets import TRAIN
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read
from s2b.rua.labels import video_name
from scripts.experience_rua import RUN, batch, locked
from scripts.experience_rua_report import require_valid, videos

SKILL_NOTE = """# SP-RUA 本地冻结技能

请解压至同版源码的独立工作副本。包含实际部署的 216 条原始重定向参考、216 条更新参考、视觉锚点、相对经验、参数与训练索引。另含 G1＋O6 的 Sparse5 推理权重与配置。训练编号只用于追溯，不提供给运行中的策略。此包不含 Qwen 权重、官方场景或原始人类录制。详见 docs/experience_reproduction.md。

本地研究材料，未上传。数据与模型仍受各自发布条款约束。
"""


def skills(run):
    manifest = read(run / "manifest.json")
    if checksum(TRAIN / "provenance.json") != manifest["provenance_sha256"]:
        raise ValueError("training manifest changed")
    provenance = read(TRAIN / "provenance.json")
    if checksum(TRAIN / "history.json") != provenance["history"]:
        raise ValueError("history changed")
    files = {}
    for name, sha in manifest["assets"].items():
        if not name.startswith("bank/"):
            continue
        path = TRAIN / name
        files[path.relative_to(ROOT).as_posix()] = (path, sha)
    for name in ["history.json", "provenance.json"]:
        path = TRAIN / name
        files[path.relative_to(ROOT).as_posix()] = (path, checksum(path))
    files["examples/onboard/frozen.json"] = (
        ROOT / "examples/onboard/frozen.json",
        manifest["assets"]["relative.json"],
    )
    for name in ("checkpoints/g1_o6_grip.onnx", "checkpoints/g1_o6_grip.yaml"):
        files[name] = (ROOT / name, manifest["sources"][name])
    files["deployment/manifest.json"] = (run / "manifest.json", checksum(run / "manifest.json"))
    files["deployment/README.md"] = (SKILL_NOTE.encode(), None)
    return files


def review(run, *, clips):
    require_valid(read(run / "summary.json"), 720)
    checks = batch.sealed(run)
    base = run.parent
    schedule = read(run / "schedule.json")
    entries = videos(run, schedule)
    files = {}

    def include(path, sha=None):
        files[path.relative_to(base).as_posix()] = (path, sha)

    for name in (
        "report.md",
        "metrics.txt",
        "summary.json",
        "tasks.csv",
        "scenes.csv",
        "categories.csv",
        "manifest.json",
        "sealed.json",
        "status.json",
        "schedule.json",
        "audit.json",
        "world_check.json",
        "replay_check.json",
    ):
        include(run / name)
    for path in sorted((run / "by_task").rglob("*")):
        if path.is_file():
            include(path)
    include(base / "videos/pass1.csv")
    if (base / "SP-RUA-G1-O6.pdf").exists():
        include(base / "SP-RUA-G1-O6.pdf")
    if (base / "README.md").exists():
        include(base / "README.md")
    for item in schedule:
        src = batch.folder(run, item)
        include(src / "complete.json", checks[str(item["id"])])
        include(src / "result.json", read(src / "complete.json")["hashes"]["result.json"])
        include(src / "rescore.json")
        if clips:
            name = video_name(item)
            include(base / "videos" / name, entries[name]["sha256"])
            include((base / "videos" / name).with_suffix(".json"))
    if clips:
        include(base / "overview.mp4", read(base / "overview.json")["sha256"])
        include(base / "overview.json")
    return files


def pack(files, path):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".writing.zip")
    digests = {}
    with ZipFile(tmp, "w", allowZip64=True) as out:
        for i, (name, (source, expected)) in enumerate(sorted(files.items()), 1):
            data = source if isinstance(source, bytes) else source.read_bytes()
            current = hashlib.sha256(data).hexdigest()
            if expected is not None and current != expected:
                raise ValueError(f"hash mismatch {name}")
            codec = ZIP_STORED if name.endswith((".npz", ".mp4", ".onnx")) else ZIP_DEFLATED
            out.writestr(name, data, compress_type=codec)
            digests[name] = current
            if i % 500 == 0:
                print(i, len(files), "packed", flush=True)
        out.writestr(
            "SHA256.json", json.dumps(digests, sort_keys=True, indent=2) + "\n", compress_type=ZIP_DEFLATED
        )
    with ZipFile(tmp) as check:
        if len(check.namelist()) != len(digests) + 1 or json.loads(check.read("SHA256.json")) != digests:
            raise ValueError("missing archive member")
        for name, value in digests.items():
            if hashlib.sha256(check.read(name)).hexdigest() != value:
                raise ValueError(f"corrupt archive {name}")
    tmp.replace(path)
    sha = checksum(path)
    path.with_suffix(".zip.sha256").write_text(f"{sha}  {path.name}\n")
    print(path, len(digests), path.stat().st_size, sha, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["skills", "review", "records"])
    p.add_argument("--root", type=Path, default=RUN)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    locked(a.root)
    entries = skills(a.root) if a.kind == "skills" else review(a.root, clips=a.kind == "review")
    pack(entries, a.out or ROOT / "releases" / f"SP-RUA-G1-O6-V2-{a.kind}.zip")
