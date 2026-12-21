# Source from bash to keep caches and temporary files inside the project.
export SPARSE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export HOME="$SPARSE_ROOT/.local/home"
export TMPDIR="$SPARSE_ROOT/.local/tmp"
export XDG_CACHE_HOME="$SPARSE_ROOT/.local/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" HF_HOME="$XDG_CACHE_HOME/huggingface"
export PYTHONPATH="$SPARSE_ROOT:$SPARSE_ROOT/.local/pkgs:$SPARSE_ROOT/.local/mj:$SPARSE_ROOT/.local/core${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
export UV_CACHE_DIR="$SPARSE_ROOT/.local/uv" UV_PYTHON_INSTALL_DIR="$SPARSE_ROOT/.local/python"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" WARP_CACHE_PATH="$XDG_CACHE_HOME/warp"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/nv" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export UV_HTTP_TIMEOUT=240 UV_HTTP_RETRIES=6
