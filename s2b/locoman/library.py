"""Vision-language planning over an unordered set of calibrated, single-motion primitives."""

import argparse
import json
from pathlib import Path

from s2b.agent import _only, ask, save
from s2b.model import ROOT
from .episode import Driver, save_run
from .advice import advise, external_advice, with_advice
from .live import DATA, PROMPTS, sha
from .motion import compile_phases
from .scene import TASKS, load

LIBRARY = ROOT / "plans/locoman"


def expand(program, library):
    """Respect the generated order exactly. No automatic sorting, insertions or fallback."""
    _only(program, ("actions",), ("actions",))
    names = program["actions"]
    if not isinstance(names, list) or not 1 <= len(names) <= 16:
        raise ValueError("Expect a list of 1-16 primitive names")
    if not all(isinstance(k, str) and k in library for k in names):
        raise ValueError("Use only names present in the dictionary")
    if len(set(names)) != len(names):
        raise ValueError("Do not repeat primitives")
    return [{"name": name, **library[name]} for name in names]


def observation(ground, library):
    obs = json.loads((ground / "robot.json").read_text())
    points = json.loads((ground / "measured.json").read_text())
    obs["visible_surfaces_m"] = {name: p["world"] for name, p in points.items()}
    # Present only the contacted location or walk destination. Actions are
    # deliberately alphabetized. There is no sequence or priority metadata.
    obs["dictionary"] = {
        k: {
            key: x[:3] if key in ("left", "right") else x
            for key, x in v.items()
            if key in ("op", "to", "sec", "left", "right", "steps")
        }
        for k, v in sorted(library.items())
    }
    return obs


def feedback(r):
    m = r["metrics"]
    return dict(
        stop=r["reason"],
        time=r["sim_seconds"],
        score=r["normalized_score"],
        steps=[v["elapsed"] for v in r["criteria"]["step_results"]],
        fell=m["fall_seen"],
        pelvis=m["pelvis_final_m"],
        object_start=m["initial_objects_m"],
        object_end=m["final_objects_m"],
        contacts=list(m["touches"])[:10],
    )


def trial(task, dst, ground, max_attempts, hints=False, supervisor=False, contacts=None):
    w = load(task)
    path = LIBRARY / (task + ".json")
    lib = json.loads(path.read_text())
    if lib["scope"] != w.scene["locoman"]["scene"] or lib["task"] != task:
        raise ValueError("workspace calibration is scene-specific")
    prompt = (PROMPTS / "library.txt").read_text()
    obs = observation(ground, lib["actions"])
    if obs["instruction"] != w.scene["locoman"]["instruction"]:
        raise ValueError("mismatched camera observation")
    static_hint = PROMPTS / "contact.json" if hints else contacts
    if static_hint:
        prompt, obs = with_advice(prompt, obs, external_advice(static_hint, task))
    mode = "qwen" if supervisor else "human" if hints else "external" if contacts else "none"
    history = []
    for i in range(max_attempts):
        d = dst / f"outer_{i:02d}"
        d.mkdir(parents=True, exist_ok=True)
        img = d / "observation.png"
        img.write_bytes((ground / "observation.png").read_bytes())
        program = None
        try:
            sysmsg, request = prompt, obs
            if supervisor:
                contact = advise(ground, obs, d / "adviser", history)
                sysmsg, request = with_advice(prompt, obs, contact)
            if (d / "raw.txt").exists():
                program = json.loads((d / "raw.txt").read_text())
            else:
                program = ask(sysmsg, request, img, d)
            phases = expand(program, lib["actions"])
            cmd = compile_phases(w, phases)
        except (TypeError, KeyError, ValueError) as exc:
            result = dict(
                status="invalid_plan", normalized_score=0.0, valid_trial=False, reason=str(exc)
            )
            save(d / "result.json", result)
            last = dict(error=str(exc))
        else:
            save(
                d / "plan.json",
                dict(
                    source="Qwen3-VL-8B-Instruct with a scene-specific pose library",
                    symbolic=program,
                    contact_source=mode,
                    library_sha256=sha(path),
                    scene=w.scene,
                    tracker_sha256=sha(w.deploy.with_suffix(".onnx")),
                    program=dict(phases=phases),
                ),
            )
            log, result = Driver(w).run(cmd)
            save_run(d, cmd, log, result)
            last = feedback(result)
        history.append(dict(folder=d.name, program=program, feedback=last))
        print(task, i, program, result["status"], result["normalized_score"], flush=True)
        save(dst / "history.json", history)
        if result["status"] == "success":
            break
        if not supervisor:
            obs["previous_trials"] = history
    save(dst / "result.json", dict(result, folder=d.name))
    return dict(
        status=result["status"],
        score=result["normalized_score"],
        first_success_s=result.get("first_success_s"),
        attempts=len(history),
        folder=d.name,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--vision", type=Path, default=DATA / "vision")
    p.add_argument("--out", type=Path)
    advice = p.add_mutually_exclusive_group()
    advice.add_argument("--hints", action="store_true", help="include explicit human contact guidance")
    advice.add_argument(
        "--supervisor", action="store_true", help="let Qwen first propose contacts from the camera"
    )
    advice.add_argument("--contacts", type=Path, help="external high-level task to contact text JSON")
    p.add_argument("--attempts", type=int, default=3, choices=range(1, 9))
    opt = p.parse_args()
    opt.out = opt.out or DATA / (
        "supervised"
        if opt.supervisor
        else "external"
        if opt.contacts
        else "guided"
        if opt.hints
        else "library"
    )
    rows = {}
    for task in opt.tasks:
        rows[task] = trial(
            task,
            opt.out / task,
            opt.vision / task / "ground",
            opt.attempts,
            opt.hints,
            opt.supervisor,
            opt.contacts,
        )
        save(opt.out / "summary.json", rows)


if __name__ == "__main__":
    main()
