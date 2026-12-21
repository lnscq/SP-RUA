"""Validate the full review bundle, then optionally archive the offline HTML player and its local files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read
from s2b.rua import batch, score
from scripts.render_rua import catalog
from scripts.review import records, rua


def validate_video(args):
    src, dst, mode, record = args
    if record["mode"] != mode or record["decoded"] != "True":
        raise ValueError(f"no complete decode of {dst}")
    if record["sha256"] != checksum(dst) or record["trajectory_sha256"] != checksum(src / "archive.npz"):
        raise ValueError(f"changed recording {dst}")
    if dst.stat().st_size != int(record["bytes"]):
        raise ValueError("invalid video size")


def index(root, workers):
    films = root / "videos"
    expected = list(catalog(root, "all"))
    dest = films / "index.csv"
    if dest.is_file():
        table = records(dest)
    else:
        table = records(films / "training.csv") + records(films / "pass1.csv")
    lookup = {r["file"]: r for r in table}
    if len(expected) != len(table) or len(lookup) != len(table):
        raise ValueError("missing or duplicate videos")
    jobs = [(src, dst, mode, lookup[str(dst.relative_to(films))]) for src, dst, mode in expected]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(validate_video, jobs))
    score.csv_write(dest, table)
    return table


def verified_row(args):
    base, r, digest = args
    p = batch.folder(base, r)
    result = read(p / "result.json")
    if batch.verify_case(base, r) != digest or result["control_sha256"] != digest:
        raise ValueError("unsealed evaluation inputs")
    if not read(p / "rescore.json")["matched"]:
        raise ValueError("unverified outcome")
    if any(
        result[k] != r[k]
        for k in ["id", "task", "scene", "seconds", "instruction", "xml_sha256", "development_overlap"]
    ):
        raise ValueError("mismatched episode")
    return score.record(p, result)


def validate(root, workers):
    base = root / "pass1"
    schedule = batch.locked(base)
    traces = batch.sealed(base)
    check = read(base / "audit.json")
    worlds = read(base / "world_check.json")
    training = read(root / "training_audit.json")
    manifest = read(base / "manifest.json")
    if (
        not check["exact"]
        or check["episodes"] != 720
        or not worlds["all_matched"]
        or worlds["episodes"] != 720
    ):
        raise ValueError("control or model audit incomplete")
    if (
        not training["exact"]
        or training["skills"] != manifest["examples"]
        or training["attempts"] != manifest["training_attempts"]
    ):
        raise ValueError("training replay incomplete")
    if sum(round(r["seconds"] / manifest["control_dt_s"]) for r in schedule) != check["ticks"]:
        raise ValueError("control tick count mismatch")
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(verified_row, [(base, r, traces[str(r["id"])]) for r in schedule]))
    summary = score.aggregate(rows)
    if summary != read(base / "summary.json"):
        raise ValueError("aggregate changed")
    if [{k: str(v) if v is not None else "" for k, v in r.items()} for r in rows] != records(
        base / "summary.csv"
    ):
        raise ValueError("published case table differs from traces")
    films = index(root, workers)
    if sum(r["mode"] == "pass1" for r in films) != 720:
        raise ValueError("not all scenes rendered")
    overview = read(root / "overview.json")
    if not overview["decoded"] or overview["sha256"] != checksum(root / "overview.mp4"):
        raise ValueError("bad overview")
    rua(root)
    files = [
        root / "index.html",
        root / "training_audit.json",
        root / "videos/index.csv",
        root / "overview.mp4",
        root / "overview.json",
    ]
    for k in [
        "report.md",
        "matrix.png",
        "summary.csv",
        "tasks.csv",
        "summary.json",
        "audit.json",
        "world_check.json",
        "manifest.json",
        "sealed.json",
        "schedule.json",
        "status.json",
        "grading.json",
    ]:
        files.append(base / k)
    if (base / "diagnosis.md").is_file():
        files.append(base / "diagnosis.md")
    for r in schedule:
        for name in ("result.json", "rescore.json"):
            files.append(batch.folder(base, r) / name)
    review = dict(
        episodes=len(rows),
        video_count=len(films),
        verified=True,
        total_frames=sum(int(r["frames"]) for r in films),
        video_bytes=sum(int(r["bytes"]) for r in films),
        control_ticks=check["ticks"],
        pass1=summary["whole"],
        files={str(k.relative_to(root)): checksum(k) for k in files},
    )
    batch.atomic(root / "verified.json", review)
    print({k: v for k, v in review.items() if k not in ("files", "pass1")}, flush=True)
    return files + [root / "verified.json"] + [root / "videos" / r["file"] for r in films]


def package(root, files, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".part")
    with ZipFile(temporary, "w", allowZip64=True) as out:
        for f in files:
            name = str(f.relative_to(root))
            if not f.resolve().is_relative_to(root.resolve()):
                raise ValueError("nonlocal review item")
            out.write(f, name, compress_type=ZIP_STORED if f.suffix in (".mp4", ".png") else ZIP_DEFLATED)
    with ZipFile(temporary) as check:
        if len(check.namelist()) != len(files) or check.testzip() is not None:
            raise ValueError("corrupt review")
    temporary.replace(path)
    digest = checksum(path)
    path.with_suffix(".zip.sha256").write_text(digest + "  " + path.name + "\n")
    print(path, path.stat().st_size, "bytes", digest, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/rua"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    files = validate(args.root, args.workers)
    if args.zip:
        package(args.root, files, args.zip)


if __name__ == "__main__":
    main()
