"""Download one pinned local vision model and verify both GGUF files."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL = (
    "Qwen/Qwen3-VL-8B-Instruct-GGUF",
    "f982a07559d4a2f6c8744d840bf6fccab30eea96",
    "qwen3vl_files.json",
    "agent",
    ["Qwen3VL-8B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"],
)


def download(job):
    repo, rev, out, entry = job
    name, size = entry["path"], entry["size"]
    dst = out / name
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
    part = dst.with_suffix(".gguf.part")
    for retry in range(10):
        if dst.exists():
            break
        offset = part.stat().st_size if part.exists() else 0
        if offset == size:
            break
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urllib.request.urlopen(req, timeout=100) as r:
                if r.status == 206 and not r.headers["Content-Range"].startswith(f"bytes {offset}-"):
                    raise RuntimeError("incorrect range")
                with part.open("ab" if r.status == 206 and offset else "wb") as stream:
                    for buf in iter(lambda: r.read(1024 * 1024), b""):
                        stream.write(buf)
                        if stream.tell() % (128 * 1024 * 1024) < 1024 * 1024:
                            print(name, f"{stream.tell() / size:.1%}", flush=True)
        except OSError as e:
            print(name, "retry", retry, type(e).__name__, getattr(e, "code", ""), flush=True)
            time.sleep(min(15, 2 * (retry + 1)))
    file = dst if dst.is_file() else part
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != entry["lfs"]["oid"]:
            raise RuntimeError("checksum mismatch: " + name)
    if file == part:
        part.replace(dst)
    print(name, "verified", flush=True)


def main():
    repo, rev, index, folder, names = MODEL
    by_name = {e["path"]: e for e in json.loads((ROOT / "references" / index).read_text())}
    out = ROOT / ".local" / folder
    out.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(download, [(repo, rev, out, by_name[name]) for name in names]))


if __name__ == "__main__":
    main()
