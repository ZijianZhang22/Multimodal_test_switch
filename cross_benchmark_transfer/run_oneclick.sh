#!/usr/bin/env bash
# CV-Bench + VSR + GQA paired English/Chinese visual reasoning (A/B Rosetta3 steering).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
BUDGET="${BUDGET:-50}"
DIM="${DIM:-128}"
MAP_SEED="${MAP_SEED:-0}"
PCA_MODE="${PCA_MODE:-shared}"
ANCHOR_CENTERING="${ANCHOR_CENTERING:-source_pool}"
IMAGE_CENTERING="${IMAGE_CENTERING:-bank}"
DEFAULT_MAP="$WORK/results_clip_${PCA_MODE}_d${DIM}_${ANCHOR_CENTERING}_${IMAGE_CENTERING}_budget_${BUDGET}"
MAP_DIR="${MAP_DIR:-$DEFAULT_MAP}"
DATA_ROOT="${DATA_ROOT:-$HERE/data}"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"
STAGE="${STAGE:-all}"
TUNE="${TUNE:-20}"
TEST="${TEST:-60}"
DATA_SEED="${DATA_SEED:-20261128}"
LAYER="${LAYER:-13}"
ALPHA="${ALPHA:-0.10}"
read -r -a BENCHMARK_LIST <<< "${BENCHMARKS:-cvbench vsr gqa}"

if [[ ! -x "$PY" ]]; then
  python3 -m venv --system-site-packages "$ROOT/visual_anchor/.venv-real"
  PY="$ROOT/visual_anchor/.venv-real/bin/python"
  "$PY" -m pip install -r "$ROOT/visual_anchor/requirements_real.txt"
fi
"$PY" -m pip install 'datasets>=3.4,<4' 'pyarrow>=15,<24'
"$PY" -m unittest discover -s "$HERE/tests" -v

need=("$WORK/features.npz" "$WORK/model_revisions.json" "$WORK/raw/flickr8kenc.caption.txt" \
      "$WORK/raw/flickr8kzhg.caption.txt" "$MAP_DIR/report.json" \
      "$MAP_DIR/text_only_${MAP_SEED}.npz" "$MAP_DIR/joint_${MAP_SEED}.npz")
missing=()
for path in "${need[@]}"; do [[ -s "$path" ]] || missing+=("$path"); done
if (( ${#missing[@]} > 0 )); then
  printf 'Missing CLIP/Rosetta assets:\n';printf '  %s\n' "${missing[@]}"
  if [[ "${AUTO_BOOTSTRAP:-1}" != 1 || "$MAP_DIR" != "$DEFAULT_MAP" || -s "$MAP_DIR/report.json" ]]; then
    echo 'Refusing to alter an incomplete/mismatched checkpoint directory.' >&2
    exit 2
  fi
  echo 'Bootstrapping 50-pair CLIP Rosetta maps with the ORIGINAL training pipeline.'
  env WORK_DIR="$WORK" BUDGETS="$BUDGET" SEEDS="$MAP_SEED" METHODS='text_only joint' \
      DIM="$DIM" PCA_MODE="$PCA_MODE" ANCHOR_CENTERING="$ANCHOR_CENTERING" \
      IMAGE_CENTERING="$IMAGE_CENTERING" DEVICE="${CLIP_DEVICE:-cuda}" \
      bash "$ROOT/visual_anchor/run_clip_native.sh"
fi

VECTOR="${VECTOR_FROM:-}"
if [[ -z "$VECTOR" && -s "/workspace/rosetta3_steering_smoke/steering_layer${LAYER}.npz" ]]; then
  VECTOR="/workspace/rosetta3_steering_smoke/steering_layer${LAYER}.npz"
  echo "Reusing previous bilingual Steering Vector: $VECTOR"
fi
for bench in "${BENCHMARK_LIST[@]}"; do
  case "$bench" in cvbench|vsr|gqa) ;; *) echo "Unsupported benchmark $bench" >&2;exit 2;; esac
  data="$DATA_ROOT/$bench"
  out="$OUT_ROOT/${bench}_tune${TUNE}_test${TEST}_seed${DATA_SEED}_layer${LAYER}_alpha${ALPHA}"
  mkdir -p "$data" "$out"
  curate=()
  if [[ "$bench" == cvbench && -n "${CV_CURATED_JSONL:-}" ]]; then
    curate=(--cv-curated "$CV_CURATED_JSONL")
  fi
  if [[ ! -s "$data/manifest.json" ]]; then
    "$PY" -u "$HERE/prepare_data.py" \
      --benchmark "$bench" --data-dir "$data" --tune "$TUNE" --test "$TEST" \
      --seed "$DATA_SEED" --translation-model "${TRANSLATION_MODEL:-facebook/nllb-200-distilled-600M}" \
      --translation-device "${TRANSLATION_DEVICE:-cuda}" \
      --translation-batch "${TRANSLATION_BATCH:-8}" "${curate[@]}"
  fi
  extra=()
  if [[ -n "$VECTOR" ]]; then extra+=(--vector-from "$VECTOR"); fi
  echo "RUN $bench stage=$STAGE tune=$TUNE test=$TEST output=$out"
  "$PY" -u "$HERE/evaluate.py" \
      --stage "$STAGE" --data-dir "$data" --out "$out" \
      --clip-work "$WORK" --map-dir "$MAP_DIR" --map-seed "$MAP_SEED" \
      --layer "$LAYER" --alpha "$ALPHA" --cap "${NORM_CAP:-0.15}" \
      --top-k "${TOP_K:-2}" --seed "${SEED:-42}" \
      --max-new-tokens "${MAX_NEW_TOKENS:-12}" \
      --encoder-batch "${ENCODER_BATCH:-16}" \
      --encoder-device "${ENCODER_DEVICE:-cpu}" --clip-device "${CLIP_DEVICE:-cuda}" \
      --model "${MODEL:-google/paligemma2-3b-mix-448}" "${extra[@]}"
  # When no previous vector was supplied, reuse the freshly fitted SAME
  # bilingual Flickr anchor vector for the next benchmark after verifying IDs.
  if [[ -z "$VECTOR" && -s "$out/steering_layer${LAYER}.npz" ]]; then
    VECTOR="$out/steering_layer${LAYER}.npz"
  fi
  echo "BENCHMARK COMPLETE: $bench. Results: $out/comparison.csv"
done