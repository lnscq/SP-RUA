"""Local multimodal planner using llama.cpp. No remote service or simulator writes."""

import base64
import json
import os
import urllib.request
from pathlib import Path


def save(path, item):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def ask(prompt, observation, image_path, folder, seed=23, *, schema=None):
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(observation, ensure_ascii=False, allow_nan=False)
    request = dict(
        model="local-vlm",
        seed=seed,
        max_tokens=1500,
        temperature=0,
        response_format={"type": "json_object"},
    )
    if schema is not None:
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": schema},
        }
    save(
        folder / "request.json",
        dict(**request, system=prompt, observation=observation, image=image_path.name),
    )
    url = "data:image/png;base64," + base64.b64encode(image_path.read_bytes()).decode()
    request["messages"] = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": text},
            ],
        },
    ]
    port = int(os.environ.get("VLM_PORT", "18653"))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(request).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as res:
        result = json.load(res)
    save(folder / "response.json", result)
    raw = result["choices"][0]["message"]["content"]
    (folder / "raw.txt").write_text(raw)
    return json.loads(raw)


def probe(w):
    p = w.profile
    return {
        "scene": w.scene,
        "robot": w.label,
        "policy": "50Hz DeploySparse5",
        "keypoints": [
            "pelvis",
            "torso_orientation",
            "left_wrist",
            "right_wrist",
            "left_ankle",
            "right_ankle",
        ],
        "rest_positions": p.rest[:, :3].round(4).tolist(),
        "palm_offsets": p.palm.round(5).tolist(),
        "toe_lengths": p.toe.tolist(),
        "stance": "both feet stay at their initial poses",
    }


def lift_request(w, goal):
    return dict(
        instruction=f"双手抱起台上的纸箱，上抬 {goal['lift'] * 100:g} 厘米，保持直立并停稳。全程双脚留在原地。",
        goal=goal,
        probe=probe(w),
    )


def lift_goal(lift=0.26):
    if not 0.21 <= lift <= 0.34:
        raise ValueError("lift target outside calibrated [0.21, 0.34] m")
    return dict(
        lift=lift,
        min_lift=0.20,
        tolerance=0.008,
        min_upright=0.99,
        max_slip=0.01,
        max_depth=0.003,
        hold_seconds=0.6,
    )


def _only(obj, allowed, required=()):
    if not isinstance(obj, dict) or set(obj) - set(allowed) or set(required) - set(obj):
        raise ValueError(f"expected fields {allowed}, required {required}")


def _number(x, lo, hi):
    if type(x) not in (int, float) or not lo <= x <= hi:
        raise ValueError(f"{x!r} must be in [{lo}, {hi}]")


def _vector(v, ranges):
    if not isinstance(v, list) or len(v) != len(ranges):
        raise ValueError(f"expected {len(ranges)} coordinates")
    for x, limits in zip(v, ranges):
        _number(x, *limits)


METRICS = {
    "upright_min",
    "min_held_lift_m",
    "contact_slip_m",
    "both_contact_fraction",
    "max_depth_m",
    "com_margin_min_m",
}


def validate_lift(program, scene, goal):
    fields = ("target", "grip", "phases", "checks")
    _only(program, fields, fields)
    if program["target"] != "box" or "mass" not in scene["objects"]["box"]:
        raise ValueError("target the movable object named box")
    grip = program["grip"]
    names = ("forward", "height", "yaw_deg")
    g1 = scene.get("robot") == "g1_o6"
    _only(grip, names + ("pitch_deg", "roll_deg"), names)
    ranges = [(-0.1, 0.04), (-0.03, 0.07), (-40.0, 12.0)] if g1 else [(0, 0.03), (0, 0.025), (-12.0, 4.0)]
    for k, bounds in zip(names, ranges):
        _number(grip[k], *bounds)
    _number(grip.get("pitch_deg", 0.0), -30.0, 45.0)
    _number(grip.get("roll_deg", 0.0), -35.0, 35.0)
    steps = program["phases"]
    if not isinstance(steps, list) or not 4 <= len(steps) <= 9:
        raise ValueError("expected 4 to 9 phases")
    seen = set()
    issues = []
    for step in steps:
        _only(
            step,
            ("name", "op", "duration", "gap", "translate", "posture", "fingers", "hold"),
            ("name", "op", "duration"),
        )
        if not isinstance(step["name"], str) or step["name"] in seen or len(step["name"]) > 60:
            raise ValueError("use short unique phase names")
        seen.add(step["name"])
        _number(step["duration"], 0.2, 3.0)
        if step["op"] == "pair":
            _number(step.get("gap"), -0.065, 0.09)
            _vector(step.get("translate", [0, 0, 0]), [(-0.06, 0.06), (-0.05, 0.05), (-0.05, 0.4)])
        elif step["op"] != "wait" or "gap" in step or "translate" in step:
            raise ValueError("only pair or wait. Wait has neither gap nor translate")
        if "hold" in step and (type(step["hold"]) is not int or step["hold"] not in (0, 1)):
            raise ValueError("hold must be 0 or 1")
        if "fingers" in step:
            kind, amount = step["fingers"]
            if kind != "brace":
                raise ValueError("use the brace finger synergy for this task")
            _number(amount, 0, 1.0)
        post = step.get("posture", {})
        _only(post, ("xy", "drop", "pitch_deg"))
        if type(post.get("drop")) in (int, float) and post["drop"] < 0:
            raise ValueError(
                f"{step['name']}.posture.drop is a positive downward distance. "
                f"Replace ALL negative drop values with their positive magnitude. "
                f"For example, use {abs(post['drop'])} instead of {post['drop']}."
            )
        _number(post.get("drop", 0), 0.0, 0.18)
        _number(post.get("pitch_deg", 0), 0.0, 45.0)
        xy = post.get("xy", [0, 0])
        _vector(xy, [(-1.0, 1.0), (-1.0, 1.0)])
        if abs(xy[0]) > 0.08 or abs(xy[1]) > 0.04:
            issues.append(
                f"{step['name']}: DELETE invalid posture.xy={xy} and REPLACE IT with "
                "[a NEGATIVE scalar between -0.04 and -0.02, 0]. The coordinate "
                "is an offset in metres relative to standing. World values are forbidden."
            )
        if step["name"] == "lift" and (
            step["op"] != "pair" or abs(step.get("translate", [0, 0, 0])[2] - goal["lift"]) > 0.0001
        ):
            issues.append(
                f"lift phase must set translate to [0,0,{goal['lift']}] in metres. "
                "A phase name by itself does not move the hands."
            )
    if "lift" not in seen or sum(s["duration"] for s in steps) > 10:
        issues.append("include lift and keep the total duration below 10 seconds")
    if not isinstance(program["checks"], list) or not 3 <= len(program["checks"]) <= 12:
        raise ValueError("choose 3 to 12 checks")
    for metric, op, value in program["checks"]:
        if metric not in METRICS or op not in (">=", ">", "<", "<="):
            raise ValueError(f"unknown metric or comparison: {metric}, {op}")
        _number(value, -1, 1)
    if issues:
        raise ValueError(" ".join(issues))
    return dict(task="lift", scene=scene, goal=goal, **program)
