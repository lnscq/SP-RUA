"""Live first-person Qwen -> DSL -> frozen Sparse5 -> MuJoCo -> LocoMan scores."""

from pathlib import Path
import json
import argparse
from hashlib import file_digest
import traceback


from s2b.model import ROOT
from s2b.agent import ask, save, _only, _vector, _number
from .scene import TASKS, load, DEFAULT
from .motion import compile_phases
from .episode import Driver, save_run

PROMPTS = ROOT / "prompts/locoman"
DATA = ROOT / "results/locoman"
SHAPES = ("open", "brace", "pinch", "wrap", "hook", "point")


def validate(program):
    _only(program, ("phases",), ("phases",))
    phases = program["phases"]
    if not isinstance(phases, list) or not 1 <= len(phases) <= 16:
        raise ValueError("expected between 1 and 16 phases")
    names = set()
    for p in phases:
        if not isinstance(p.get("name"), str) or not 0 < len(p["name"]) <= 64 or p["name"] in names:
            raise ValueError("each phase needs a short unique name")
        names.add(p["name"])
        if p["op"] == "walk":
            _only(p, ("op", "name", "to", "steps", "period", "lead", "rise", "arms"), ("to",))
            _vector(p["to"], [(-0.4, 3.0), (-1.0, 1.0), (-180, 180)])
            if type(p.get("steps", 2)) != int:
                raise ValueError("integer number of steps")
            _number(p.get("steps", 2), 2, 28)
            _number(p.get("period", 0.64), 0.35, 1.2)
            _number(p.get("rise", 0.065), 0.02, 0.17)
            if p.get("lead", "left") not in ("left", "right") or p.get("arms", "swing") not in (
                "swing",
                "fixed",
            ):
                raise ValueError("invalid leading foot or arm mode")
            continue
        _number(p["sec"], 0.2, 3.0)
        if p["op"] == "wait":
            _only(p, ("name", "op", "sec"))
        elif p["op"] == "pose":
            _only(p, ("name", "op", "sec", "body", "left", "right", "left_hand", "right_hand"))
            if "body" in p:
                _vector(p["body"], [(-0.14, 0.14), (-0.16, 0.16), (0, 0.19), (-15, 48), (-55, 55)])
            for side in ("left", "right"):
                if side in p:
                    _vector(p[side], [(-0.5, 3.5), (-1.5, 1.5), (0.15, 1.5)] + [(-180, 180)] * 3)
                if side + "_hand" in p:
                    kind, v = p[side + "_hand"]
                    if kind not in SHAPES:
                        raise ValueError("unknown synergy")
                    _number(v, 0, 1)
        else:
            raise ValueError("only walk, pose or wait")
    return phases


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def plan(task, folder, ground, w, retry=None):
    folder.mkdir(exist_ok=True, parents=True)
    text = (PROMPTS / "controller.txt").read_text()
    instructions = json.loads((PROMPTS / "hints.json").read_text())
    obs = json.loads((ground / "robot.json").read_text())
    obs["surface_xyz_m"] = {
        k: v["world"] for k, v in json.loads((ground / "measured.json").read_text()).items()
    }
    obs["guidance"] = instructions[task]
    if retry:
        obs["repair"] = retry
    image = folder / "observation.png"
    if not (folder / "raw.txt").exists():
        image.write_bytes((ground / "observation.png").read_bytes())
        program = ask(text, obs, image, folder, 23)
    else:
        program = json.loads((folder / "raw.txt").read_text())
    phases = validate(program)
    cmd = compile_phases(w, phases)
    save(
        folder / "plan.json",
        dict(program=program, scene=w.scene, tracker_sha256=sha(w.deploy.with_suffix(".onnx"))),
    )
    return cmd


def live(task, root, vision, scene="scene_10", tracker=DEFAULT):
    folder = root / task
    ground = vision / task / "ground"
    w = load(task, scene, tracker)
    if (folder / "result.json").is_file():
        return json.loads((folder / "result.json").read_text())
    retry = None
    for attempt in range(3):
        dst = folder / f"outer_{attempt:02d}"
        try:
            cmd = plan(task, dst, ground, w, retry)
            break
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            retry = dict(error=str(e), previous=(dst / "raw.txt").read_text()[:3000])
            print(task, "compile error", e, flush=True)
            save(dst / "diagnostics.json", retry)
    else:
        result = dict(status="invalid_plan", normalized_score=0.0, valid_trial=False, reason="compile")
        save(folder / "result.json", result)
        return result
    print(task, "plan compiled", cmd.stats, flush=True)
    log, result = Driver(w).run(cmd)
    save_run(dst, cmd, log, result)
    save(folder / "result.json", {**result, "folder": dst.name})
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    a.add_argument("--out", type=Path, default=DATA / "first_pass")
    a.add_argument("--vision", type=Path, default=DATA / "vision")
    a.add_argument("--scene", default="scene_10")
    a.add_argument("--tracker", default=DEFAULT)
    opt = a.parse_args()
    rows = {}
    for k in opt.tasks:
        try:
            r = live(k, opt.out, opt.vision, opt.scene, opt.tracker)
            rows[k] = {
                x: r.get(x)
                for x in ("status", "reason", "sim_seconds", "normalized_score", "valid_trial")
            }
            print(k, rows[k], flush=True)
        except Exception:
            traceback.print_exc()
            rows[k] = dict(status="error")
        save(opt.out / "summary.json", rows)
