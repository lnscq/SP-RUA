"""Plan -> compile -> simulate -> verify -> repair -> independent t=0 replay."""

import json
from pathlib import Path

import numpy as np

from .agent import ask, lift_goal, lift_request, save, validate_lift
from .model import ROOT, World
from .plan import compile_plan
from .sim import Command, run
from .verify import evaluate, ilc_update


def record(folder, cmd, log, verdict):
    folder.mkdir(exist_ok=True, parents=True)
    save(folder / "verify.json", verdict)
    save(folder / "compile.json", dict(phases=cmd.phases, **cmd.stats))
    np.savez_compressed(folder / "rollout.npz", **log)


def replay(spec, cmd, source):
    """Re-simulate from the scene, comparing to the first simulation, never replay qpos."""
    fresh = World(spec["scene"])
    check = run(fresh, cmd, spec["target"])
    verdict = evaluate(check, cmd, spec)
    diffs = {
        k: float(np.max(np.abs(check[k] - source[k])))
        for k in ("qpos", "qvel", "actual", "object", "force", "ctrl")
    }
    verdict["max_absolute_replay_deltas"] = diffs
    for key in ("shaft", "finger_ctrl_500hz"):
        if key in check:
            diffs[key] = float(np.max(np.abs(check[key] - source[key])))
    if max(diffs.values()) > 1e-8:
        verdict["failed"].append("replay_disagreement")
        verdict["passed"] = False
    return verdict


def replay_saved(folder):
    folder = Path(folder)
    spec = json.loads((folder / "plan.json").read_text())
    state = json.loads((folder / "compile.json").read_text())
    with np.load(folder / "rollout.npz", allow_pickle=False) as data:
        cmd = Command(data["ref"], data["fingers"], data["hold"], state["phases"])
        return replay(spec, cmd, data)


def attempt(w, spec, folder, max_inner=4):
    if not 0 <= max_inner <= 4:
        raise ValueError("PD-ILC allows 0 to 4 corrections")
    save(folder / "plan.json", spec)
    cmd = base = compile_plan(w, spec)
    history = []
    for n in range(max_inner + 1):
        log = run(w, cmd, spec["target"])
        verdict = evaluate(log, cmd, spec)
        iteration = folder / f"inner_{n:02d}"
        record(iteration, cmd, log, verdict)
        history.append(dict(inner=n, failed=verdict["failed"], metrics=verdict["metrics"]))
        m = verdict["metrics"]
        print(
            f"  inner {n}   lift {m['final_lift_m']:.4f} m   tilt {m['peak_object_tilt_deg']:.2f}"
            f" deg   slip {m['contact_slip_m'] * 1e3:.2f} mm   failed {verdict['failed']}",
            flush=True,
        )
        if verdict["passed"]:
            break
        continuous = {"lift_error_m", "min_held_lift_m", "steady_range_m", "final_speed_m_s"}
        if set(verdict["failed"]) - continuous or n == max_inner:
            break
        cmd = ilc_update(base, cmd, log, spec)
    return cmd, log, verdict, history


def accept(out, spec, cmd, log, verdict):
    check = replay(spec, cmd, log)
    if not check["passed"]:
        save(out / "replay_failure.json", check)
        raise RuntimeError("the candidate failed uninterrupted replay")
    dest = out / "accepted"
    record(dest, cmd, log, verdict)
    save(dest / "plan.json", spec)
    save(dest / "replay.json", check)


def feedback(verdict, program, prev):
    """Translate failure evidence to suggestions, without editing any program."""
    m = verdict["metrics"]
    d = {
        key: round(m[key], 5)
        for key in (
            "final_lift_m",
            "peak_object_tilt_deg",
            "pitch_sign_at_peak",
            "upright_min",
            "contact_slip_m",
            "both_digit_fraction",
            "both_contact_fraction",
            "clear_of_support_s",
            "normal_left_N",
            "normal_right_N",
            "max_depth_m",
            "min_pelvis_z_m",
            "wrist_mean_error_m",
        )
    }
    hints = []
    if m["peak_object_tilt_deg"] > 8.1 or m["both_digit_fraction"] < 0.9:
        if m["both_digit_fraction"] < 0.9:
            hints.append(
                "The thumbs and fingers need a wider contact moment arm. "
                "Select an unused, more negative yaw than your last failed angle. Keep other parameters fixed."
            )
        elif m["both_contact_fraction"] < 0.95:
            hints.append(
                "Your tilted hands were too far apart. Increase squeeze by making gap more negative."
            )
        else:
            hints.append("Change grip yaw or the forward contact offset. Keep the wrists level.")
    if m["normal_left_N"] < 9 or m["normal_right_N"] < 9:
        hints.append("Normal force is low. Use a few mm more preload on both sides.")
    if m["min_pelvis_z_m"] < 0.52:
        hints.append("Recover upright stance, reduce pelvis travel and slow down.")
    if m["clear_of_support_s"] < 0.6:
        hints.append("Check the lift translation, preload and final dwell.")
    return dict(
        failed=verdict["failed"],
        measured=d,
        suggestions=hints,
        attempted_grips=prev[-4:],
        image="simulated state near maximum tilt",
    )


def plan_live(scene, out, goal=None, max_outer=8, max_inner=4, resume=False, seed=23):
    """VLM authors every PlanSpec. Untrusted model data are parsed only as JSON."""
    from .visual import Camera

    goal = goal or lift_goal()
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError(f"use a fresh output directory or resume {out}")
    out.mkdir(parents=True, exist_ok=True)
    w = World(scene)
    prompt = (ROOT / "prompts" / ("lift_g1_o6.txt" if w.is_g1 else "lift.txt")).read_text()
    obs = lift_request(w, goal)
    initial = obs.copy()
    history, prev, rejected = [], [], []
    q = w.initial
    with Camera(scene) as cam:
        for it in range(max_outer):
            folder = out / f"outer_{it:02d}"
            folder.mkdir(exist_ok=True)
            image = folder / "observation.png"
            print(f"VLM attempt {it}", flush=True)
            program = None
            try:
                if resume and (folder / "raw.txt").exists():
                    stored = json.loads((folder / "request.json").read_text())
                    if (
                        stored["observation"]["probe"]["scene"] != scene
                        or stored["observation"]["goal"] != goal
                    ):
                        raise RuntimeError("resume requires the same scene and goal")
                    program = json.loads((folder / "raw.txt").read_text())
                else:
                    cam.render(q, distance=2.26).save(image)
                    program = ask(prompt, obs, image, folder, seed)
                spec = validate_lift(program, scene, goal)
                if any(program == v for v in rejected):
                    raise ValueError(
                        f"Identical failed motion. Choose a NEW yaw, avoid {[g['yaw_deg'] for g in prev]}."
                    )
            except (ValueError, TypeError, KeyError) as error:
                failure = {"compile_errors": str(error)}
                print(f"  DSL rejected: {error}", flush=True)
                if not (folder / "diagnostics.json").exists():
                    save(folder / "diagnostics.json", failure)
                history.append(dict(outer=it, **failure))
                obs = dict(initial, previous=program, diagnostics={**failure, "attempted_grips": prev})
                save(out / "history.json", history)
                continue
            print(f"  grip {spec['grip']}", flush=True)
            cmd, log, verdict, inner = attempt(w, spec, folder, max_inner)
            history.append(dict(outer=it, grip=program["grip"], trials=inner))
            save(out / "history.json", history)
            if verdict["passed"]:
                accept(out, spec, cmd, log, verdict)
                return verdict
            rejected.append(program)
            prev.append(program["grip"])
            diagnostics = feedback(verdict, program, prev)
            save(folder / "diagnostics.json", diagnostics)
            obs = dict(initial, previous=program, diagnostics=diagnostics)
            q = log["qpos"][np.argmin(abs(cmd.time - verdict["metrics"]["tilt_peak_time_s"]))]
    return {"passed": False, "failed": ["repair_budget_exhausted"]}
