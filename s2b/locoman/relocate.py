"""Additional held-out evaluation. Move a single object at reset, with no changes to the frozen client."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from s2b.agent import save
from s2b.onboard.intent import generate
from s2b.onboard.reflect import read
from s2b.onboard.vision import View, describe

from . import practice, scene
from .evaluate import FILES, locked
from .freeze import VARIANTS, checksum, verify
from .observe import observe

# This is simulator configuration. Names refer to top-level bodies in the benchmark.
BODIES = {
    "source": dict(
        lid="laptop001_mount",
        kick="football_mount",
        cart="pushable_hand_truck_mount",
        drawer="drawer_top_071_can_base3_mount",
        pick="source_green_cylinder_on_square_table_mount",
    ),
    "target": dict(
        kick="kick_football_goal",
        cart="destination_garage_mount",
        drawer="drawer_mount",
        pick="green_box_target_container_mount",
    ),
}
DIRECTIONS = dict(left=(0.0, 1.0), right=(0.0, -1.0), forward=(1.0, 0.0), back=(-1.0, 0.0))


def layouts():
    cases = {}
    for kind, targets in BODIES.items():
        for direction, unit in DIRECTIONS.items():
            cases[f"{kind}_{direction}"] = {}
            for task, body in targets.items():
                # A target on the floor can be displaced farther than one on a table.
                distance = 0.10 if kind == "target" and task in ("kick", "cart") else 0.04
                cases[f"{kind}_{direction}"][task] = dict(
                    body=body, offset=[distance * u for u in unit], kind=kind, direction=direction
                )
    return cases


@contextmanager
def reset_translation(spec):
    """Scope a single MJCF translation to this isolated simulator process.

    Worlds created by the original device, the renderer and the judge must all see
    the identical edited XML. No changes to source files, qpos during simulation,
    robot pose, optical calibration, checker, body controller or skill retrieval.
    """
    original = scene.assemble

    def translated(doc, description, visual):
        info = description["locoman"]
        if "translation" in info and info["translation"] != spec:
            raise ValueError("conflicting layout")
        if BODIES[spec["kind"]][info["task"]] != spec["body"]:
            raise ValueError("wrong translation")
        assembled = original(doc, description, visual)
        body = assembled.find("./worldbody/body[@name='" + spec["body"] + "']")
        if body is None:
            raise ValueError("missing reset body")
        pos = np.fromstring(body.get("pos"), sep=" ")
        if pos.shape != (3,):
            raise ValueError("missing initial translation")
        angle = description["root_yaw"]
        x, y = spec["offset"]
        pos[:2] += [x * np.cos(angle) - y * np.sin(angle), x * np.sin(angle) + y * np.cos(angle)]
        body.set("pos", " ".join(format(float(x), ".17g") for x in pos))
        info["translation"] = spec
        return assembled

    practice.world.cache_clear()
    scene.assemble = translated
    try:
        yield
    finally:
        scene.assemble = original
        practice.world.cache_clear()


def register(root):
    verify(root)
    folder = root / "objects"
    if folder.exists():
        raise FileExistsError("object study exists")
    save(
        folder / "protocol.json",
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            frozen=checksum(root / "freeze/manifest.json"),
            reset_code=checksum(Path(__file__)),
            design=layouts(),
            variants=list(VARIANTS),
            robot_pose="home",
            scene="scene_10",
            denominator="Every registered layout. No retry or exclusion based on scores.",
            task="Shift exactly one rigid object root in the horizontal plane. Keep original robot start.",
        ),
    )
    print("registered", sum(len(items) for items in layouts().values()), flush=True)


def verify_protocol(root):
    libs = verify(root)
    p = read(root / "objects/protocol.json")
    if p["reset_code"] != checksum(Path(__file__)) or p["frozen"] != checksum(root / "freeze/manifest.json"):
        raise ValueError("changed code or memory")
    if p["design"] != layouts():
        raise ValueError("changed layouts")
    return libs


def capture_one(job):
    folder, task, spec = job
    if not (folder / "observation.json").is_file():
        with reset_translation(spec):
            observe(task, "scene_10", folder, "native")
    return str(folder)


def capture(root, workers):
    verify_protocol(root)
    todo = []
    for name, items in layouts().items():
        for task, spec in items.items():
            todo.append((root / "objects" / name / "input" / task, task, spec))
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(capture_one, todo):
            print(path, flush=True)


def infer(root, names):
    verify_protocol(root)
    for name in names:
        folder = root / "objects" / name
        for task in sorted(layouts()[name]):
            src = folder / "input" / task
            dst = folder / "vision" / task
            if (dst / "features.json").exists() or (dst / "error.json").exists():
                continue
            try:
                if not (dst / "intent.json").is_file():
                    generate(src, dst)
                if (dst / "image.png").read_bytes() != (src / "rgb_0000.png").read_bytes():
                    raise ValueError("changed exposure")
                save(dst / "features.json", describe(View(src), read(dst / "intent.json")))
            except ValueError as error:
                save(dst / "error.json", dict(error=str(error)))
            print(name, task, "planned", flush=True)
        print("complete", name, flush=True)


def trials(root, names, libs):
    from .evaluate import plan

    for name in names:
        base = root / "objects" / name
        for task, spec in layouts()[name].items():
            scans = practice.expected(base / "input" / task)
            for variant in VARIANTS:
                feat, weights, hit, error = plan(base, task, libs[variant])
                dst = root / "objects" / "evaluation" / name / task / variant
                job = (task, "scene_10", "native", dst, feat, weights, scans, True, True, "home")
                log = dict(retrieved=hit, planning_error=error, policy=variant, scan=scans)
                yield job, log, spec


def one_case(item):
    job, log, spec = item
    with reset_translation(spec):
        return locked((job, log))


def control(root, names, workers):
    libs = verify_protocol(root)
    if (root / "objects/evaluation/sealed.json").is_file():
        raise FileExistsError("already locked")
    todo = list(trials(root, names, libs))
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(one_case, todo):
            print(path, flush=True)


def seal(root):
    libs = verify_protocol(root)
    index = {}
    dst = root / "objects"
    if (dst / "evaluation/sealed.json").exists():
        raise FileExistsError("already sealed")
    for job, _, _ in trials(root, layouts(), libs):
        folder = job[3]
        if not (folder / "decision.json").exists():
            raise FileNotFoundError(folder)
        from .explore import completed
        if not completed(job):
            raise ValueError("unfinished test")
        index[str(folder.relative_to(dst))] = {k: checksum(folder / k) for k in FILES}
    save(
        dst / "evaluation/sealed.json",
        dict(
            utc=datetime.now(timezone.utc).isoformat(), manifest=checksum(dst / "protocol.json"), trials=index
        ),
    )
    print("sealed", len(index), "object tests", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--stage", choices=["register", "capture", "infer", "control", "seal"], required=True)
    p.add_argument("--layouts", nargs="+", choices=layouts(), default=list(layouts()))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.stage == "register":
        register(a.root)
    elif a.stage == "capture":
        capture(a.root, a.workers)
    elif a.stage == "infer":
        infer(a.root, a.layouts)
    elif a.stage == "control":
        control(a.root, a.layouts, a.workers)
    else:
        seal(a.root)


if __name__ == "__main__":
    main()
