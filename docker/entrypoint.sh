#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME=/usr/local/cuda
export CUDA_PATH=/usr/local/cuda
export PATH="/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR=/opt/torch_extensions

cd /opt/BWformer

python3 -c "import torch; print('torch', torch.__version__, 'torch.version.cuda', torch.version.cuda, 'cuda available', torch.cuda.is_available())"
python3 -c "import cv2; print('cv2', cv2.__version__)"

# Patch setup.py once to allow FORCE_CUDA=1 (idempotent)
if grep -q "torch.cuda.is_available() and CUDA_HOME is not None" models/ops/setup.py; then
  # Ensure os is imported (setup.py already imports os in typical layouts; this makes patch robust)
  if ! grep -q "^import os" models/ops/setup.py; then
    sed -i "1iimport os" models/ops/setup.py
  fi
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
