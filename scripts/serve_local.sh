#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ./local_env.sh
D="${VLM_MODEL_DIR:-$SPARSE_ROOT/.local/agent}"
model="$D/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
vision="$D/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
exec "${LLAMA_SERVER:-$D/bin/llama-server}" -m "$model" --mmproj "$vision" --alias local-vlm \
  -t "${VLM_THREADS:-16}" -tb "${VLM_BATCH_THREADS:-24}" --host 127.0.0.1 --port "${VLM_PORT:-18653}" \
  -np 1 -c 12288 -ngl "${VLM_GPU_LAYERS:-0}" --no-webui --image-max-tokens 512 --jinja
