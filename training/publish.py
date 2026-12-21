"""Publish a frozen local tracker without overwriting an earlier release."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import yaml
import numpy as np

from s2b.model import ROOT, World
from s2b.policy import Policy
from s2b.agent import save


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def publish(source, name):
    source = source.resolve().with_suffix(".yaml")
    if name not in ("g1_o6_grip", "g1_o6_base", "g1_o6_final"):
        raise ValueError("unknown deployment name")
    cfg = yaml.safe_load(source.read_text())
    target = ROOT / "checkpoints" / name
    files = [target.with_suffix(e) for e in (".yaml", ".onnx", ".check.npz", ".json")]
    if any(p.exists() for p in files):
        raise FileExistsError(f"refusing to overwrite {target}")
    w = World({"robot": "g1_o6"}, deploy=source)
    net = Policy(w).net
    with np.load(source.with_suffix(".check.npz"), allow_pickle=False) as d:
        pred = net.run(None, {i.name: d[i.name] for i in net.get_inputs()})
        err = {i.name: float(np.max(abs(x - d[i.name]))) for i, x in zip(net.get_outputs(), pred)}
    if not all(v < 0.001 for v in err.values()):
        raise ValueError("ONNX export disagrees with the training checkpoint")
    cfg["model_path"] = files[1].name
    shutil.copyfile(source.with_suffix(".onnx"), files[1])
    shutil.copyfile(source.with_suffix(".check.npz"), files[2])
    files[0].write_text(yaml.safe_dump(cfg, sort_keys=False))
    ckpt = ROOT / "training/runs" / source.parent.name / f"ckpt_{int(source.stem):06}.pt"
    metadata = dict(
        source=str(source.relative_to(ROOT)),
        original=str(ckpt.relative_to(ROOT)),
        sha256={p.name: sha(p) for p in files[:3] + [ckpt]},
        ort_max_abs_error=err,
        tests=json.loads((source.with_suffix("") / "summary.json").read_text()),
    )
    save(files[-1], metadata)
    print(name, metadata["sha256"], err)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("name")
    a = parser.parse_args()
    publish(a.source, a.name)
