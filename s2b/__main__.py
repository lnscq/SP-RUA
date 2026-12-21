"""Run a real G1 + O6 or RP1 + DH116S rollout from a saved plan or a VLM."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .agent import lift_goal, save, validate_lift
from .harness import accept, attempt, plan_live, replay_saved
from .model import DT, ROOT, SUBSTEPS, World, scene_xml, vec
from .plan import compile_plan
from .policy import Policy
from .sim import Command, run
from .verify import common, tracking

SCENES = {"g1": ROOT / "plans/g1_o6_scene.json", "rp1": ROOT / "plans/box_scene.json"}
SAVED = {"g1": ROOT / "results/g1_vlm_lift", "rp1": ROOT / "results/vlm_lift"}


def read_json(p):
    return Path(p).resolve().read_text(encoding="utf-8")


def new_folder(p):
    if p.exists() and (not p.is_dir() or any(p.iterdir())):
        raise FileExistsError(f"output folder is occupied: {p}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def policy_info(w):
    net = Policy(w).net

    def shapes(ports):
        return {x.name: x.shape for x in ports}

    model = w.deploy.with_suffix(".onnx")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        name=w.label,
        model=model.name,
        sha256=digest,
        inputs=shapes(net.get_inputs()),
        outputs=shapes(net.get_outputs()),
        keypoints=w.keypoints,
        ctrl_hz=round(1 / DT),
        physics_hz=round(SUBSTEPS / DT),
        mujoco=mj.__version__,
        body_joints=w.joints,
        finger_targets=w.fingers,
        hand_joint_count=sum(int(w.m.body_jntnum[i]) for hand in w.hand_ids for i in hand),
        joint_couplings=w.m.neq,
        rest_positions=w.profile.rest.tolist(),
        palm_in_wrist_m=w.profile.palm.tolist(),
        shoulder_reach_m=w.profile.reach.tolist(),
    )


def export_mjcf(w, path):
    """Include a reset keyframe and portable asset filenames relative to the XML."""
    doc = scene_xml(w.scene, visual=True)
    path = path.resolve()
    path.parent.mkdir(exist_ok=True, parents=True)
    for item in doc.find("asset"):
        if "file" in item.attrib:
            item.set("file", os.path.relpath(item.get("file"), path.parent))
    keys = doc.find("keyframe")
    if keys is None:
        keys = ET.SubElement(doc, "keyframe")
    ET.SubElement(keys, "key", name="start", qpos=vec(w.initial), ctrl=vec(w.reset().ctrl))
    ET.indent(doc)
    path.write_text(ET.tostring(doc, encoding="unicode"))
    m = mj.MjModel.from_xml_path(str(path))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("start").id)
    mj.mj_forward(m, d)
    np.testing.assert_allclose(d.qpos, w.initial, atol=1e-10)
    np.testing.assert_allclose(d.xpos, w.reset().xpos, atol=1e-8)
    return dict(mjcf=str(path), nq=m.nq, nu=m.nu, keyframe="start", nbody=m.nbody)


def report(verdict):
    print(json.dumps(verdict, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if verdict.get("passed", True) else 1


def load_command(filename, w):
    with np.load(filename, allow_pickle=False) as d:
        poses = np.asarray(d["ref"], dtype=np.float64)
        n = len(poses)
        if "time" in d and not np.allclose(np.asarray(d["time"]), np.arange(n) * DT, rtol=0, atol=1e-6):
            raise ValueError("input data must be at 50 Hz starting at t=0")
        fingers = d["fingers"] if "fingers" in d else np.zeros((n, len(w.fingers)))
        hold = d["hold"] if "hold" in d else np.zeros(n)
    cmd = Command(poses, fingers, hold)
    cmd.check(len(w.fingers))
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["info", "replay", "run", "compile", "track", "live", "export"])
    ap.add_argument(
        "--robot", choices=tuple(SCENES), default="g1", help="select the sample scene and run"
    )
    ap.add_argument("--scene", type=Path, help="scene JSON, overrides a plan's scene")
    ap.add_argument("--program", type=Path, help="raw agent JSON or complete PlanSpec JSON")
    ap.add_argument(
        "--ref", type=Path, help="50 Hz NPZ containing ref[N,6,7], optional fingers and hold"
    )
    ap.add_argument("--folder", type=Path, help="accepted folder used for replay")
    ap.add_argument("--out", type=Path, help="new results folder, XML path for export")
    ap.add_argument("--lift", type=float, help="desired displacement, metres")
    ap.add_argument("--inner", type=int, choices=range(5), default=4)
    ap.add_argument("--outer", type=int, default=8)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    base = SAVED[a.robot]
    if a.mode == "replay":
        return report(replay_saved(a.folder or base / "accepted"))
    if a.mode in ("live", "compile", "run", "track", "export") and a.out is None:
        ap.error("--out is required for this operation")
    if a.mode == "track" and a.ref is None:
        ap.error("--ref is required for direct tracking")
    program = {}
    if a.mode in ("run", "compile"):
        sample = "g1_o6_lift.json" if a.robot == "g1" else "rp1_lift.json"
        program = json.loads(read_json(a.program or ROOT / "examples" / sample))
    scene = program.get("scene") if not a.scene else None
    if scene is None:
        scene = json.loads(read_json(a.scene or SCENES[a.robot]))
    if a.mode == "live":
        goal = lift_goal(a.lift if a.lift is not None else 0.26)
        return report(plan_live(scene, a.out, goal, a.outer, a.inner, a.resume, a.seed))
    w = World(scene)
    if a.mode == "info":
        return report(policy_info(w))
    if a.mode == "export":
        return report(export_mjcf(w, a.out))
    out = new_folder(a.out)
    save(out / "policy.json", policy_info(w))
    if a.mode == "track":
        cmd = load_command(a.ref, w)
        log = run(w, cmd, "box" if "box" in scene.get("objects", {}) else None)
        np.savez_compressed(out / "rollout.npz", **log)
        p, ang = tracking(log)
        stats = common(log)
        stats["mean_angle_deg"] = dict(zip(w.keypoints, ang.mean(axis=0).tolist()))
        stats["mean_position_m"] = {
            k: v for j, (k, v) in enumerate(zip(w.keypoints, p.mean(axis=0).tolist())) if j != 1
        }
        save(out / "tracking.json", stats)
        return report(stats)
    goal = lift_goal(a.lift if a.lift is not None else program.get("goal", {}).get("lift", 0.26))
    if a.mode == "compile" and "checks" not in program:
        spec = {**program, "scene": scene}
    else:
        # Preserve invariant checks independently of any assertions generated by the VLM.
        raw = {k: v for k, v in program.items() if k not in ("task", "scene", "goal")}
        spec = validate_lift(raw, scene, goal)
    cmd = compile_plan(w, spec)
    save(out / "plan.json", spec)
    save(out / "compile.json", dict(phases=cmd.phases, **cmd.stats))
    np.savez_compressed(
        out / "command.npz", ref=cmd.ref, fingers=cmd.fingers, hold=cmd.hold, time=cmd.time
    )
    if a.mode == "compile":
        return report(dict(frames=len(cmd.time), shape=cmd.ref.shape, **cmd.stats))
    cmd, log, verdict, history = attempt(w, spec, out, max_inner=a.inner)
    save(out / "history.json", history)
    if verdict["passed"]:
        accept(out, spec, cmd, log, verdict)
    return report(verdict)


if __name__ == "__main__":
    raise SystemExit(main())
