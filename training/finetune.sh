#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?pass a new output run name}"
init="${2:?pass the full state checkpoint}"
shift 2
mode=--init
if [[ "${1:-}" == "--resume" ]]; then
    mode=--resume
    shift
fi
bash training/train.sh "$name" --robot g1o6 --o6-edits --motion_dir "$PWD/data/g1/post" \
    --kp_steps 0 --kp_aux .1 "$mode" "$init" --iterations 8000 --ckpt_every 1000 \
    --ckpt_minutes 15 --ckpt_at 500,1500,2500,3500 --lr .0001 --pi_lr_mult 1 \
    --lr_decay_ret 0 --lr_decay_by 0 --foot_stance .36 --wrist_std .041 \
    --wrist_kernel 1.05 --wrist_ori_kernel .68 --wrist_ori_std .22 \
    --wrist_payload .72 --payload_p0 .50 --grip --grip_mass 0.3,2.4 \
    --grip_share .48 --grip_seed .28 --grip_mu .6,1.0 --grip_need_mu .70 "$@"
