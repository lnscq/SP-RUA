"""One backend for every model decision, from initial DSL through the last rescan."""

from contextlib import contextmanager
from unittest.mock import patch

from s2b.agent import ask as qwen
from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.model import DT
from s2b.onboard.memory import validate
from s2b.onboard.reflect import read
from s2b.rua import backend, client
from scripts import experience_live as live
from scripts import experience_rua as rua
from scripts.codex_vision import ASTRA, OPENING, invoke
from scripts.subgoal_live import Interactive
from scripts.subgoal_report import check_observation

ARMS = {"qwen": "Qwen3-VL-8B", "astra": "Codex CLI · Astra"}
INTERFACES = {"qwen": "local-vlm", "astra": "codex-cli"}


@contextmanager
def model(arm):
    # One process runs only one simulation. In particular, second_look uses the
    # imported reference in intent, not the normal rua.client.request wrapper.
    infer = {"qwen": qwen, "astra": invoke}[arm]

    def dispatch(prompt, state, image, folder, seed=23, *, schema=None):
        check_observation(state)
        if schema is None:
            if prompt != client.PROMPT:
                raise RuntimeError("unknown unstructured request")
            schema = OPENING
        if (folder / "response.json").exists():
            raise RuntimeError("model reply already exists for this decision")
        return infer(prompt, state, image, folder, seed, schema=schema)

    with patch("s2b.rua.client.ask", dispatch), patch("s2b.onboard.intent.ask", dispatch):
        yield


def audit(folder, arm):
    """Check every response, including optional relocalization and rescan requests."""
    if read(folder / "condition.json")["arm"] != arm:
        raise ValueError("wrong condition")
    calls = {}
    for path in sorted((folder / "plan").rglob("request.json")):
        src = path.parent
        key = str(src.relative_to(folder / "plan"))
        req, res = read(path), read(src / "response.json")
        check_observation(req["observation"])
        if req["model"] != INTERFACES[arm] or req["response_format"]["type"] != "json_schema":
            raise ValueError(f"mixed backend or wrong output format at {key}")
        image = checksum(src / req["image"])
        if arm == "astra":
            if (
                res["model"] != ASTRA
                or res["interface"] != "codex exec"
                or res["blind_cached"]
                or res["image_sha256"] != image
            ):
                raise ValueError(f"invalid live Astra response at {key}")
            raw = res["answer"]
        else:
            if res["model"] != "local-vlm":
                raise ValueError(f"wrong Qwen response model {res['model']}")
            raw = res["choices"][0]["message"]["content"]
        if (src / "raw.txt").read_text() != raw:
            raise ValueError("reply differs")
        calls[key] = res["model"]
    meta = read(folder / "complete.json")
    if meta["duration"] >= meta["scan"] * DT:
        required = {"baseline", "semantic", "agent/00_0000"}
        if not required.issubset(calls):
            raise ValueError(f"missing independent opening {required - set(calls)}")
        if (
            read(folder / "plan/baseline/request.json")["response_format"]["json_schema"]["schema"]
            != OPENING
        ):
            raise ValueError("different initial DSL")
    return calls


def trial(root, arm, row, port):
    dst = rua.batch.folder(root / arm, row)
    spec = backend.setup(row["task"], row["scene"])
    if spec["locoman"] != {k: v for k, v in row.items() if k not in ("id", "development_overlap")}:
        raise ValueError("reset changed")
    if arm == "astra" and port != 0:
        raise ValueError("local VLM disabled in Astra worker")
    limit = live.physics.integer_steps(row["seconds"], DT, "timeout")
    condition = {
        "arm": arm,
        "label": ARMS[arm],
        "mode": "repair",
        "split": "locoman",
        "training_only": False,
        "offset_m": [0, 0],
        "live_from_start": True,
        "manifest": checksum(root / "manifest.json"),
    }

    def controller(*args):
        save(dst / "condition.json", condition)
        return Interactive(*args, limit=limit, mode="repair")

    # Keep the original scheduler adapter (including its source lock) intact.
    with model(arm), patch.object(live, "Control", controller):
        live.run(spec, dst, validate(read(rua.RUN / "relative.json")), rua.RUN / "bank", port)
    seal = rua.verify(root / arm, row)
    calls = audit(dst, arm)
    meta = read(dst / "complete.json")
    result = read(dst / "result.json")
    initial = {
        k: v
        for k, v in meta["hashes"].items()
        if k.startswith("input/rgb_")
        or k in {"input/observation.json", "input/calibration.json", "environment.json"}
    }
    return {
        "seal": seal,
        "initial": initial,
        "calls": calls,
        "steps": result["control_steps"],
        "status": result["status"],
        "score": result["score"],
        "elapsed_s": meta["elapsed_s"],
    }
