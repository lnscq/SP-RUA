"""Contact advice is generated once per planning attempt. No high-level calls during control."""

from pathlib import Path
import json

from s2b.agent import _only, ask, save
from .live import PROMPTS


def validate_text(s):
    if not isinstance(s, str) or not 1 <= len(s.strip()) <= 1600:
        raise ValueError("contact advice must be a nonempty string of at most 1600 characters")
    return s.strip()


def external_advice(path, task):
    """An external supervisor can supply a JSON object mapping task IDs to text."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or task not in data:
        raise ValueError(f"contact map needs a string for {task}")
    return validate_text(data[task])


def advise(ground, request, out, history):
    """The first prompt sees no task-specific hint, motion sequence or simulator state.
    Later prompts get the most recent outcome, plus available action names.
    """
    out.mkdir(parents=True, exist_ok=True)
    prompt = (PROMPTS / "supervisor.txt").read_text()
    obs = dict(instruction=request["instruction"])
    if history:
        obs.update(last_simulation=history[-1], available_primitives=sorted(request["dictionary"]))
    img = out / "observation.png"
    img.write_bytes((ground / "observation.png").read_bytes())
    if (out / "raw.txt").is_file():
        obj = json.loads((out / "raw.txt").read_text())
    else:
        obj = ask(prompt, obs, img, out)
    _only(obj, ("contact",), ("contact",))
    text = validate_text(obj["contact"])
    save(out / "advice.json", dict(contact=text))
    return text


def with_advice(prompt, obs, text):
    return (
        prompt
        + "\nReview the following contact requirements carefully and include every prerequisite motion. "
        + text,
        dict(obs, physical_constraints=text),
    )
