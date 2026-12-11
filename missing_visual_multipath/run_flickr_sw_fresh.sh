#!/usr/bin/env bash
# Fresh-Pod setup for Flickr8K Swahili and matched text controls.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
PY="$ROOT/visual_anchor/.venv-real/bin/python"
WORK="$ROOT/visual_anchor/real_work_clip_native"
LANG_WORK="$ROOT/multilingual_rosetta/work"
DEVICE="${DEVICE:-cuda}"
BATCH="${ENCODE_BATCH:-32}"
mkdir -p "$HF_HOME" "$WORK" "$LANG_WORK"
# Use the CUDA-enabled PyTorch already provided by the RunPod image.
python3 - "$DEVICE" <<'PY'
import sys, torch
print("Base PyTorch", torch.__version__, "CUDA", torch.version.cuda, flush=True)
if sys.argv[1].startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("Choose a RunPod PyTorch GPU image with working CUDA before running setup.")
if tuple(map(int,torch.__version__.split("+")[0].split(".")[:2])) < (2,6):
    raise SystemExit("Use a PyTorch >=2.6 GPU image, to avoid replacing the base torch wheel.")
PY
if [[ ! -x "$PY" ]]; then python3 -m venv --system-site-packages "$ROOT/visual_anchor/.venv-real"; fi
"$PY" -m pip install -r "$ROOT/visual_anchor/requirements_real.txt" pandas
"$PY" - "$DEVICE" <<'PY'
import sys, torch
assert not sys.argv[1].startswith("cuda") or torch.cuda.is_available(), "CUDA unavailable in venv"
print("Environment ready:",torch.__version__,flush=True)
PY
echo "=== 1/4: synthetic math smoke test ==="
"$PY" -u missing_visual_multipath/flickr_sw_textcontrol.py --self-test
echo "=== 2/4: original Flickr8K-CN features ==="
if [[ ! -s "$WORK/features.npz" ]]; then
    "$PY" -u visual_anchor/prepare_real.py --work "$WORK" --encoders clip \
        --clip-model openai/clip-vit-base-patch32 --split-seed 42 \
        --test-limit 1000 --diagnostic-dim 256 --device "$DEVICE" --batch-size "$BATCH"
fi
echo "=== 3/4: German and French text features ==="
"$PY" -u multilingual_rosetta/prepare_languages.py --work "$WORK" --out "$LANG_WORK" \
    --languages de fr --device "$DEVICE" --batch-size "$BATCH"
echo "=== 4/4: Swahili and matched-pivot experiment ==="
"$PY" -u missing_visual_multipath/flickr_sw_textcontrol.py --work "$WORK" \
    --language-work "$LANG_WORK" --device "$DEVICE" --batch "$BATCH" "$@"
