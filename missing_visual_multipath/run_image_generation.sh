#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
PY=visual_anchor/.venv-real/bin/python
if [[ ! -x "$PY" || ! -s visual_anchor/real_work_clip_native/features.npz ]]; then
  BRIDGE_ONLY=1 DIM=256 bash visual_anchor/run_clip_native.sh
fi
"$PY" -m pip install 'huggingface-hub==0.36.2' 'transformers==4.51.3' 'diffusers==0.32.2' 'accelerate==1.6.0' 'datasets==3.6.0' sacrebleu
"$PY" -c 'import torch,transformers,diffusers; from diffusers import KandinskyV22Pipeline; assert torch.cuda.is_available()'
"$PY" -u multilingual_rosetta/prepare_languages.py --work visual_anchor/real_work_clip_native --out multilingual_rosetta/work --languages de fr
exec "$PY" -u missing_visual_multipath/bridge_image_generation.py "$@"
