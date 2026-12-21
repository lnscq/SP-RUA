"""Prepare the same G1 body drive and FK parameters as the Sparse5 exporter."""

import sys
from pathlib import Path
import yaml
import partymimic.grip  # noqa: F401  Load robot types before the exporter.
from partymimic.motion import sparse5_bodies
from partymimic.robot import get_robot
from partymimic.mdp import obs_err_dim

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "vendor/partymimic/tools"))
from deploy_yaml import build_sparse5

spec = get_robot("g1mj")
names = [spec.tracked_bodies[i] for i in sparse5_bodies(spec.tracked_bodies)]
cfg = build_sparse5("g1_sparse5.onnx", 10, spec, names, list(range(1, 11)), obs_err_dim("sparse5"))
(root / "training/g1_profile.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
