#!/usr/bin/env bash
# Source only for PartyMimic training. Use local_env.sh for 4.0.0 rollouts.
source "$(dirname "${BASH_SOURCE[0]}")/../local_env.sh"
export VIRTUAL_ENV="$SPARSE_ROOT/.local/train"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$SPARSE_ROOT/vendor/partymimic/src:$SPARSE_ROOT"
export WANDB_MODE=disabled MPLBACKEND=Agg
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${TRAIN_DEVICE:-0}"
export OMP_NUM_THREADS=4
unset PYOPENGL_PLATFORM MUJOCO_GL
export TORCHINDUCTOR_COMPILE_THREADS=8
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pyc"
unset PYTHONDONTWRITEBYTECODE
