#!/usr/bin/env bash
# A: Rosetta3 retrieval + VLM steering; B: Rosetta3-guided fitted binary steering.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
MAP_SEED="${MAP_SEED:-0}"
BUDGET="${BUDGET:-50}"
DIM="${DIM:-128}"
PCA_MODE="${PCA_MODE:-shared}"
ANCHOR_CENTERING="${ANCHOR_CENTERING:-source_pool}"
IMAGE_CENTERING="${IMAGE_CENTERING:-bank}"
DEFAULT_MAP="$WORK/results_clip_${PCA_MODE}_d${DIM}_${ANCHOR_CENTERING}_${IMAGE_CENTERING}_budget_${BUDGET}"
MAP_DIR="${MAP_DIR:-$DEFAULT_MAP}"
DATA="${MMBENCH_DATA:-/workspace/vlm_A_zh_seed42/mmbench_dev_bilingual}"
STAGE="${STAGE:-all}"
TUNE_LIMIT="${TUNE_LIMIT:-80}"
TEST_OFFSET="${TEST_OFFSET:-100}"
TEST_LIMIT="${TEST_LIMIT:-100}"
LAYER="${LAYER:-13}"
ALPHA="${ALPHA:-0.10}"
OUT="${OUT:-$HERE/outputs/a_b_l${LAYER}_a${ALPHA}_tune${TUNE_LIMIT}_test${TEST_OFFSET}_${TEST_LIMIT}}"

if [[ ! -x "$PY" ]]; then
  python3 -m venv --system-site-packages "$ROOT/visual_anchor/.venv-real"
  PY="$ROOT/visual_anchor/.venv-real/bin/python"
  "$PY" -m pip install -r "$ROOT/visual_anchor/requirements_real.txt"
fi
"$PY" -m unittest discover -s "$HERE/tests" -v

REQUIRED=("$WORK/features.npz" "$WORK/model_revisions.json"
          "$WORK/raw/flickr8kenc.caption.txt" "$WORK/raw/flickr8kzhg.caption.txt"
          "$MAP_DIR/report.json" "$MAP_DIR/text_only_${MAP_SEED}.npz" "$MAP_DIR/joint_${MAP_SEED}.npz")
MISSING=()
for f in "${REQUIRED[@]}"; do [[ -s "$f" ]] || MISSING+=("$f"); done
if (( ${#MISSING[@]} > 0 )); then
  echo 'Missing required CLIP-Rosetta3 assets:'; printf '  %s\n' "${MISSING[@]}"
  if [[ "${AUTO_BOOTSTRAP:-1}" != '1' || "$MAP_DIR" != "$DEFAULT_MAP" ]]; then
    echo 'Use a complete compatible MAP_DIR or set AUTO_BOOTSTRAP=1 for default map.' >&2; exit 2
  fi
  if [[ -s "$MAP_DIR/report.json" ]]; then
    echo 'Existing Rosetta report lacks requested maps; use original complete checkpoints, do not overwrite report.' >&2
    exit 2
  fi
  echo 'Fitting missing original Rosetta3 checkpoints (not training CLIP/VLM)...'
  env WORK_DIR="$WORK" BUDGETS="$BUDGET" SEEDS="$MAP_SEED" \
      METHODS='text_only joint' DIM="$DIM" PCA_MODE="$PCA_MODE" \
      ANCHOR_CENTERING="$ANCHOR_CENTERING" IMAGE_CENTERING="$IMAGE_CENTERING" \
      DEVICE="${CLIP_DEVICE:-cuda}" \
      bash "$ROOT/visual_anchor/run_clip_native.sh"
fi
if [[ ! -f "$DATA/manifest.json" ]]; then
  mkdir -p "$DATA"
  "$PY" "$ROOT/vlm_unsupervised_transfer/prepare_mmbench.py" --out "$DATA" \
    --tune-size "${DATA_TUNE_SIZE:-200}" --seed "${DATA_SEED:-42}"
fi

echo "Rosetta3+steering: stage=$STAGE layer=$LAYER alpha=$ALPHA tune=$TUNE_LIMIT test-offset=$TEST_OFFSET test-limit=$TEST_LIMIT"
"$PY" -u "$HERE/experiment.py" \
   --stage "$STAGE" --clip-work "$WORK" --map-dir "$MAP_DIR" \
   --data-dir "$DATA" --out "$OUT" --map-seed "$MAP_SEED" \
   --layer "$LAYER" --alpha "$ALPHA" --top-k "${TOP_K:-2}" \
   --max-relative-norm "${NORM_CAP:-0.15}" \
   --tune-limit "$TUNE_LIMIT" --test-offset "$TEST_OFFSET" --test-limit "$TEST_LIMIT" \
   --max-new-tokens "${MAX_NEW_TOKENS:-8}" --seed "${SEED:-42}" \
   --encoder-batch "${ENCODER_BATCH:-16}" \
   --encoder-device "${ENCODER_DEVICE:-cpu}" --clip-device "${CLIP_DEVICE:-cuda}" \
   --model "${MODEL:-google/paligemma2-3b-mix-448}"