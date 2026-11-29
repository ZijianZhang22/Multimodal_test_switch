#!/usr/bin/env bash
# Frozen encoder visual-OT hyperparameter selection on separate TRAIN anchor holdout.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
LANG_WORK="${LANG_WORK:-$HERE/work}"
OUT="${OUT:-/workspace/rosetta_visual_ot_tuning_v1}"
read -r -a LANGS <<< "${LANGUAGES:-zh de}"
read -r -a SEEDS <<< "${SEEDS:-0 1}"
read -r -a LAMBDAS <<< "${VISUAL_LAMBDAS:-0 0.25 0.5 1.0 2.0}"
read -r -a STEPS <<< "${ITERATIONS_GRID:-20}"
read -r -a POOLS <<< "${THIRD_POOLS:-visual caption}"
if [[ ! -x "$PY" ]]; then echo "Missing $PY; run multilingual_rosetta/run_oneclick.sh first" >&2;exit 2;fi
if [[ ! -s "$WORK/features.npz" ]]; then echo "Missing frozen Flickr features at $WORK" >&2;exit 2;fi
for lang in "${LANGS[@]}"; do
  if [[ "$lang" != zh && ! -s "$LANG_WORK/${lang}_features.npz" ]];then echo "Missing language features: $lang" >&2;exit 2;fi
done
"$PY" -m unittest discover -s "$HERE/tests" -v
"$PY" -u "$HERE/tune_visual_ot.py" \
  --work "$WORK" --language-dir "$LANG_WORK" --out "$OUT" \
  --languages "${LANGS[@]}" --budget "${BUDGET:-50}" \
  --val-size "${VAL_SIZE:-200}" --val-seed "${VAL_SEED:-20261128}" \
  --seeds "${SEEDS[@]}" --lambdas "${LAMBDAS[@]}" \
  --iterations "${STEPS[@]}" --third-pools "${POOLS[@]}" \
  --dim "${DIM:-128}" --batch "${BATCH:-256}" \
  --clusters "${CLUSTERS:-20}" --restarts "${RESTARTS:-5}"