#!/usr/bin/env bash
# Single detached batch. Keep all pre-existing GPU processes intact.
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?provide a fresh experiment name}"
[[ "$name" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || exit 2
source ../local_env.sh
source ./local_env.sh
export PYTHONPATH="$PWD/../.local/native320:$PYTHONPATH" LP_NUM_THREADS=1
export PYOPENGL_PLATFORM=osmesa MUJOCO_GL=osmesa OPENCV_FFMPEG_THREADS=1
export VLM_MODEL_DIR="${VLM_MODEL_DIR:-$PWD/../.local/agent}"
export LLAMA_SERVER="${LLAMA_SERVER:-$PWD/.local/serve-gpu}"
dir="$PWD/results/subgoal/$name"
mkdir -p "$dir"
mkdir "$dir/services"
echo "$$" > "$dir/launcher.pid"
ports=()
pids=()
cleanup() {
    code=$?
    trap - EXIT
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    echo "$code" > "$dir/exit_code"
    date -u
    exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
date -u
for gpu in 0 1 2 3 4 5 6 7; do
    port=$((${FIRST_PORT:-18880}+gpu))
    if curl -s --max-time 2 "http://127.0.0.1:$port/health" >/dev/null; then
        echo "Port $port already occupied"
        exit 1
    fi
    CUDA_VISIBLE_DEVICES="$gpu" VLM_GPU_LAYERS=99 VLM_PORT="$port" VLM_THREADS=3 VLM_BATCH_THREADS=4 \
        bash scripts/serve_local.sh > "$dir/services/gpu_$gpu.log" 2>&1 &
    pids+=("$!")
    ports+=("$port")
    echo "$!" > "$dir/services/gpu_$gpu.pid"
done
for gpu in "${!ports[@]}"; do
    deadline=$((SECONDS+180))
    until curl -fs --max-time 3 "http://127.0.0.1:${ports[gpu]}/health" | grep -q '"ok"'; do
        if ! kill -0 "${pids[gpu]}" 2>/dev/null || ((SECONDS>deadline)); then
            echo "GPU $gpu failed to start, see service log"
            exit 1
        fi
        sleep 1
    done
    echo "Qwen server on GPU $gpu, PID ${pids[gpu]}, ready"
done
python3 -u -m scripts.locoman_duel "$name" --model-dir "$VLM_MODEL_DIR" --ports "${ports[@]}"
