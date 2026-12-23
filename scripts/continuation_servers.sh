#!/usr/bin/env bash
# Local inference processes for this experiment only. The caller owns their lifetime.
set -eu
cd "$(dirname "$0")/.."
source ../local_env.sh
source ./local_env.sh
log=results/subgoal/continuation/logs
mkdir -p "$log"
pids=()
cleanup() {
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
    for p in "${pids[@]}"; do wait "$p" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 0' TERM INT
echo "$$" > "$log/session.pid"
for i in 0 1 2 3 4 5 6 7; do
    port=$((18930+i))
    if curl -s --max-time 2 "http://127.0.0.1:$port/health" >/dev/null; then
        echo "Port $port occupied" >&2
        exit 1
    fi
    CUDA_VISIBLE_DEVICES="$i" VLM_GPU_LAYERS=99 VLM_PORT="$port" VLM_THREADS=3 VLM_BATCH_THREADS=4 \
      LLAMA_SERVER="$PWD/.local/serve-gpu" VLM_MODEL_DIR="$PWD/../.local/agent" \
      bash scripts/serve_local.sh >"$log/qwen_$i.log" 2>&1 &
    pids+=("$!")
    echo "$!" > "$log/qwen_$i.pid"
done
wait -n
