#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source training/env.sh
name="${1:?pass run name}"
shift
out="$SPARSE_ROOT/training/runs/$name"
mkdir -p "$out"
python -u training/launch.py train --robot g1mj --interface sparse5 \
    --motion_dir "$SPARSE_ROOT/data/g1/mix" --log_dir "$out" \
    --kp_skip --kp_aux 1 --kp_steps 20000 --iterations 12000 \
    --ckpt_every 1000 --ckpt_minutes 30 --log_every 50 \
    --wrist_payload 1.2 --act_lag 0,0 --wrist_frame world \
    --foot_stance 0.1 --dr_solref '' --dr_armature '' --dr_damping '' \
    "$@" 2>&1 | tee -a "$out/stdout.log"
