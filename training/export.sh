#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ckpt="${1:?pass a PartyMimic .pt checkpoint}"
output="${2:-checkpoints/g1_sparse5.onnx}"
mkdir -p "$(dirname "$output")"
(
    source training/env.sh
    export MOTION_DIR="$SPARSE_ROOT/data/g1/mix"
    python -u training/launch.py export "$ckpt" "$output"
)
source local_env.sh
python - "$output" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from s2b.model import World
from s2b.policy import Policy

path = Path(sys.argv[1])
w = World({"robot":"g1_o6"}, deploy=path.with_suffix(".yaml"))
net = Policy(w).net
with np.load(path.with_suffix(".check.npz"),allow_pickle=False) as check:
    out = net.run(None,{i.name:check[i.name] for i in net.get_inputs()})
    delta = {n.name:float(np.max(abs(check[n.name]-value))) for n,value in zip(net.get_outputs(),out)}
    print(json.dumps(dict(ort_max_abs_error=delta)))
    assert max(delta.values()) < 1e-3
PY
