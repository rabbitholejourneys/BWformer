#!/usr/bin/env bash
set -euo pipefail

export MAMBA_ROOT_PREFIX=/opt/micromamba
export CONDA_DEFAULT_ENV=bwformer
export CONDA_PREFIX=/opt/micromamba/envs/bwformer
export PATH="$CONDA_PREFIX/bin:$MAMBA_ROOT_PREFIX/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
export CUDA_PATH=/usr/local/cuda
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR=/opt/torch_extensions

cd /opt/BWformer

python -c "import torch; print('torch', torch.__version__, 'torch.version.cuda', torch.version.cuda, 'cuda available', torch.cuda.is_available())"
python -c "import cv2; print('cv2', cv2.__version__)"

# Patch setup.py once to allow FORCE_CUDA=1 (idempotent)
if grep -q "torch.cuda.is_available() and CUDA_HOME is not None" models/ops/setup.py; then
  sed -i "s/torch.cuda.is_available() and CUDA_HOME is not None/(torch.cuda.is_available() or (os.getenv('FORCE_CUDA','0')=='1')) and CUDA_HOME is not None/" models/ops/setup.py
fi

# Build extension if not present
if ! ls models/ops/*MultiScaleDeformableAttention*.so >/dev/null 2>&1; then
  echo "[entrypoint] building MultiScaleDeformableAttention..."
  cd models/ops
  rm -rf build
  FORCE_CUDA=1 sh make.sh
  cd /opt/BWformer
else
  echo "[entrypoint] extension already built."
fi

exec "$@"
