"""Render the live trial archive on several EGL devices, or decode every frame using PyAV."""

import argparse
import csv
import hashlib
import io
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def prepare_device(cards):
    # Set EGL's device *before* importing MuJoCo inside each spawned process.
    rank = multiprocessing.current_process()._identity[-1] - 1
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(cards[rank % len(cards)])
    from scripts import render_rua
    from scripts.experience_render import full_views

    render_rua.full_views = full_views
    if os.environ.get("SP_RUA_VIDEO_ENCODER") == "pyav":
        render_rua.write_mp4 = encode_av


def encode_av(path, size, fps, frames):
    """Keep FFmpeg in process, with the same rate, color format and encoder as the CLI."""
    from fractions import Fraction

    import av
    import numpy as np

    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".working.mp4")
    count = 0
    with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as output:
        stream = output.add_stream("libx264", rate=Fraction(fps))
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 2
        stream.options = {"crf": "18", "preset": "veryfast"}
        for page in frames:
            if page.size != size or page.mode != "RGB":
                raise ValueError("unexpected frame")
            frame = av.VideoFrame.from_ndarray(np.asarray(page), format="rgb24")
            frame.pts = count
            frame.time_base = 1 / Fraction(fps)
            for part in stream.encode(frame):
                output.mux(part)
            count += 1
        for part in stream.encode():
            output.mux(part)
    tmp.replace(path)
    return count


def encode(job):
    from scripts.render_rua import render

    return render(job)


def decode(job):
    import av
    import numpy as np

    from s2b.locoman.freeze import checksum
    from s2b.onboard.reflect import read

    src, dst, mode = job
    meta = read(dst.with_suffix(".json"))
    raw = dst.read_bytes()
    if (
        meta["mp4"] != hashlib.sha256(raw).hexdigest()
        or meta["mode"] != mode
        or meta["source"] != checksum(src / "archive.npz")
    ):
        raise ValueError(f"source or output hash mismatch {dst}")
    if mode == "pass1":
        n = read(src / "result.json")["control_steps"]
        size = (1280, 720)
        fps = 12.5
    else:
        with np.load(src / "archive.npz", allow_pickle=False) as data:
            n = len(data["qpos"]) - 1
        size = (672, 428)
        fps = 10
    with av.open(io.BytesIO(raw), mode="r") as movie:
        if len(movie.streams.video) != 1:
            raise ValueError(f"expected one video stream {dst}")
        stream = movie.streams.video[0]
        codec = stream.codec_context
        codec.thread_count = 1
        codec.options = {"err_detect": "explode"}
        if (
            codec.name != "h264"
            or stream.average_rate != fps
            or (codec.width, codec.height) != size
            or list(size) != meta["size"]
            or meta["fps"] != fps
            or meta["frames"] != stream.frames
        ):
            raise ValueError(f"invalid video header {dst}")
        count = 0
        for frame in movie.decode(stream):
            if (
                frame.is_corrupt
                or (frame.width, frame.height) != size
                or frame.pts is None
                or abs(float(frame.pts * frame.time_base) - count / fps) > 1e-6
            ):
                raise ValueError(f"corrupt or discontinuous {dst} frame {count}")
            count += 1
        duration = float(stream.duration * stream.time_base)
    if (
        count != meta["frames"]
        or meta["source_ticks"] != n
        or abs(duration - count / fps) > 1e-6
        or abs(duration - meta["end_hold_frames"] / fps - n * 0.02) > 2.1 / fps
    ):
        raise ValueError(f"truncated {dst}")
    return dict(
        file=str(dst),
        mode=mode,
        duration_s=round(duration, 4),
        fps=fps,
        frames=count,
        bytes=len(raw),
        sha256=meta["mp4"],
        trajectory_sha256=meta["source"],
        decoded=True,
    )


def catalog(root, kind):
    if kind == "pass1":
        from s2b.experience.batch import batch
        from s2b.onboard.reflect import read
        from scripts import render_rua
        from scripts.experience_rua import locked

        run = root / "pass1"
        if "official_revision" in read(run / "manifest.json"):
            locked(run)
            if not read(run / "replay_check.json")["all_matched"]:
                raise ValueError("verify replay before rendering")
        else:
            batch.locked(run)
        jobs = list(render_rua.catalog(root, kind))
        if len(jobs) != 720:
            raise ValueError("incomplete schedule")
        jobs.sort(key=lambda j: -read(j[0] / "result.json")["control_steps"])
    else:
        from scripts.experience_video import catalog as practice

        jobs = list(practice(root, [kind]))
    if not jobs or len(jobs) != len({j[1] for j in jobs}):
        raise ValueError("bad video inventory")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["encode", "decode"])
    parser.add_argument("--root", type=Path, default=Path("results/rua_live"))
    parser.add_argument("--kind", choices=["pass1", "training", "validation"], default="pass1")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cards", type=int, nargs="+", default=list(range(8)))
    opt = parser.parse_args()
    root = opt.root.resolve()
    jobs = catalog(root, opt.kind)
    start = time.monotonic()
    settings = {}
    if opt.operation == "encode":
        if opt.kind != "pass1":
            parser.error("render training recordings with scripts.experience_video")
        if os.environ.get("MUJOCO_GL") != "egl":
            parser.error("set MUJOCO_GL=egl PYOPENGL_PLATFORM=egl")
        settings.update(
            mp_context=multiprocessing.get_context("spawn"), initializer=prepare_device, initargs=(opt.cards,)
        )
    else:
        import av

        print("decoder", av.__version__, flush=True)
    print(opt.operation, len(jobs), "videos", flush=True)
    rows = []
    with ProcessPoolExecutor(opt.workers, **settings) as pool:
        futures = {pool.submit(encode if opt.operation == "encode" else decode, job): job[1] for job in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                record = f.result()
            except Exception as e:
                raise RuntimeError(f"video error {futures[f]}") from e
            if opt.operation == "decode":
                record["file"] = str(Path(record["file"]).relative_to(root / "videos"))
                rows.append(record)
            if i == 1 or i % 25 == 0 or i == len(jobs):
                print(i, len(jobs), round(time.monotonic() - start, 2), flush=True)
    if opt.operation == "decode":
        path = root / "videos" / (opt.kind + ".csv")
        tmp = path.with_suffix(".part")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: r["file"]))
        tmp.replace(path)
        print(
            "decoded",
            len(rows),
            "videos",
            sum(r["frames"] for r in rows),
            "frames",
            sum(r["bytes"] for r in rows),
            "bytes",
            flush=True,
        )


if __name__ == "__main__":
    main()
