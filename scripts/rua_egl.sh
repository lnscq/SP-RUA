#!/usr/bin/env bash
# Source the project environment first. Override the device count for smaller machines.
set -euo pipefail
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
kind=${1:-all}
count=${GPU_COUNT:-1}
workers=${WORKERS_PER_GPU:-2}
ids=()
mkdir -p .local
for ((k=0;k<count;k++));do
    MUJOCO_EGL_DEVICE_ID=$k python -u -m scripts.render_rua --kind "$kind" --shard "$k" --shards "$count" \
        --workers "$workers" >".local/egl-rua-$kind-$k.log" 2>&1 &
    ids+=($!)
done
status=0
for process in "${ids[@]}"; do wait "$process" || status=1; done
exit "$status"
