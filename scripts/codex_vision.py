"""Run a single image-only Astra inference in a fresh, tool-free Codex CLI session."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.onboard.intent import CHOICES
from s2b.onboard.reflect import read
from s2b.subgoal.agent import enum, obj
from scripts.replan_eval import checked_prefix
from scripts.subgoal_live import STORE, run
from scripts.subgoal_report import check_observation

HEADER = "Respond as the robot's vision model using only this attached sensor image and supplied text. Do not use tools or inspect files. Answer with JSON only.\n"
ASTRA = "gpt-6.3-astra"
MOVE = obj(
    action=enum((*CHOICES, "imitate")),
    tool=enum(("left", "right", "both", "feet")),
    part={"type": "string"},
    destination={"anyOf": [{"type": "string"}, {"type": "null"}]},
)
OPENING = obj(moves={"type": "array", "minItems": 1, "maxItems": 6, "items": MOVE})


def question(prompt, state):
    check_observation(state)
    return HEADER + prompt + "\n" + json.dumps(state, ensure_ascii=False, allow_nan=False)


def run_cli(command, work, q, folder):
    """Only reconnect if the CLI has delivered no answer. Never resample a decision."""
    failures = []
    for delay in (0, 4, 15, 45, 120):
        time.sleep(delay)
        output = work / "out.json"
        try:
            proc = subprocess.run(
                command, cwd=work, input=q, text=True, capture_output=True, timeout=300, check=False
            )
        except subprocess.TimeoutExpired:
            if output.exists() and output.stat().st_size:
                raise RuntimeError("CLI timed out after producing output")
            reason = "timeout"
        else:
            if output.exists() and output.stat().st_size:
                if proc.returncode:
                    raise RuntimeError("CLI failed after producing an answer")
                return output.read_text(), proc.stderr
            reason = f"exit {proc.returncode}, no output"
            if re.search(
                r"invalid_request_error|invalid_json_schema|unauthorized|invalid schema|unknown model",
                proc.stderr,
                re.IGNORECASE,
            ):
                raise RuntimeError(f"CLI configuration error: {proc.stderr[-350:]}")
        failures.append(reason)
        save(folder / "transport.json", failures)
    raise RuntimeError(f"Codex CLI unavailable: {failures}")


def invoke(prompt, state, image, folder, seed=23, *, schema=None, blind=None):
    if schema is None:
        schema = OPENING
    q = question(prompt, state)
    folder.mkdir(parents=True, exist_ok=True)
    req = {
        "model": "codex-cli",
        "system": prompt,
        "observation": state,
        "image": image.name,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": schema},
        },
    }
    save(folder / "request.json", req)
    start = time.monotonic()
    if blind:
        if (
            (blind / "input.txt").read_text() != q
            or read(blind / "schema.json") != schema
            or checksum(blind / "camera.png") != checksum(image)
        ):
            raise RuntimeError("blind request differs")
        raw = (blind / "out.json").read_text()
        log = (blind / "run.log").read_text()
        wall = float((blind / "end").read_text()) - float((blind / "start").read_text())
    else:
        with tempfile.TemporaryDirectory(dir=STORE) as tmp:
            work = Path(tmp)
            shutil.copyfile(image, work / "camera.png")
            save(work / "schema.json", schema)
            command = [
                "codex",
                "exec",
                "-m",
                ASTRA,
                "-s",
                "read-only",
                "--ephemeral",
                "--skip-git-repo-check",
                "--disable",
                "apps",
                "--disable",
                "shell_tool",
                "--disable",
                "unified_exec",
                "--disable",
                "hooks",
                "--disable",
                "shell_snapshot",
                "--disable",
                "memories",
                "-c",
                'web_search="disabled"',
                "-c",
                "project_doc_max_bytes=0",
                "-c",
                "analytics.enabled=false",
                "--color",
                "never",
                "-C",
                tmp,
                "--output-schema",
                "schema.json",
                "-o",
                "out.json",
                "--image",
                "camera.png",
                "-",
            ]
            raw, log = run_cli(command, work, q, folder)
            wall = time.monotonic() - start
    if re.search(r"^(exec|tool|apply patch)\s*$", log, re.MULTILINE):
        raise RuntimeError("not a pure image reply")
    model = re.search(r"^model: (.*)$", log, re.MULTILINE).group(1)
    if model != ASTRA:
        raise RuntimeError("unexpected model for Astra request")
    meta = {
        "interface": "codex exec",
        "model": model,
        "wall_s": round(wall, 3),
        "blind_cached": bool(blind),
        "image_sha256": checksum(image),
        "answer": raw,
    }
    save(folder / "response.json", meta)
    (folder / "raw.txt").write_text(raw)
    return json.loads(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("dest")
    p.add_argument("--blind")
    p.add_argument("--start", type=int, default=1)
    args = p.parse_args()
    src, dest, blind = [(STORE / n).resolve() if n else None for n in (args.source, args.dest, args.blind)]
    if any(not n.is_relative_to(STORE.resolve()) for n in (src, dest, blind) if n):
        p.error("outside store")
    hist = read(src / "plan/agent/timeline.json")
    if not 0 <= args.start < len(hist):
        p.error("missing intervention")
    cutoff = hist[args.start]["tick"]
    paths = ["plan/baseline/", "plan/semantic/"] + [
        f"plan/agent/{i:02d}_{e['tick']:04d}/" for i, e in enumerate(hist[: args.start])
    ]
    hashes = {
        name: h
        for name, h in read(src / "complete.json")["hashes"].items()
        if name.startswith(tuple(paths))
    }
    cached, used = checked_prefix(src / "plan", dest / "plan", hashes)
    calls = []

    def ask(prompt, state, image, folder, seed=23, *, schema=None):
        name = str(folder.relative_to(dest) / "request.json")
        if name in hashes:
            return cached(prompt, state, image, folder, seed, schema=schema)
        if not calls and name != f"plan/agent/{args.start:02d}_{cutoff:04d}/request.json":
            raise RuntimeError("unexpected first live call")
        result = invoke(
            prompt, state, image, folder, seed, schema=schema, blind=blind if not calls else None
        )
        calls.append(name)
        return result

    condition = read(src / "condition.json")
    i = int(src.name.split("_")[0])
    with patch("s2b.rua.client.ask", ask), patch("s2b.onboard.intent.ask", ask):
        run(i, dest, condition["mode"], condition["offset_m"], 0)
    if len(used) != sum(x.endswith("/request.json") for x in hashes) or not calls:
        raise RuntimeError("incomplete prefix")
    save(
        dest / "substitution.json",
        {
            "source": args.source,
            "start": args.start,
            "cutoff": cutoff,
            "calls": calls,
            "opening": hashes,
            "source_lock": checksum(src / "complete.json"),
            "adapter": checksum(Path(__file__)),
        },
    )


if __name__ == "__main__":
    main()
