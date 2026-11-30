#!/usr/bin/env bash
# Place rosetta_cd_eval/ in root of Multimodal_test_switch.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
CLIP_WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
LANG_WORK="${LANG_WORK:-$ROOT/multilingual_rosetta/work}"
MAP_OUT="${MAP_OUT:-/workspace/rosetta_multilingual_cd_b50_s0}"
REPORT_OUT="${REPORT_OUT:-/workspace/rosetta_cd_report_b50_s0}"
LANGUAGES="${LANGUAGES:-zh de}"
METHODS="${METHODS:-pairs_only text_only joint joint_caption}"
BUDGET="${BUDGET:-50}"
MAP_SEED="${MAP_SEED:-0}"
MODE="${MODE:-both}"
read -r -a LANG_ARRAY <<< "$LANGUAGES"
read -r -a METHOD_ARRAY <<< "$METHODS"
if [[ "${FIT:-1}" == "1" ]]; then
  echo '[1/2] Fitting multilingual Rosetta3 maps (or safely reusing existing maps) ...'
  RUN_STEERING=0 CLIP_WORK="$CLIP_WORK" LANG_WORK="$LANG_WORK" OUT="$MAP_OUT" \
    LANGUAGES="$LANGUAGES" METHODS="$METHODS" BUDGETS="$BUDGET" SEEDS="$MAP_SEED" \
    DIM="${DIM:-128}" DEVICE="${DEVICE:-cuda}" \
    bash "$ROOT/multilingual_rosetta/run_oneclick.sh"
fi
if [[ ! -x "$PY" ]]; then echo "Missing Python interpreter $PY" >&2; exit 2; fi
"$PY" -m unittest discover -s "$HERE/tests" -v
echo '[2/2] Evaluating composed mappings and zero-shot classification ...'
"$PY" -u "$HERE/evaluate_cd.py" \
  --mode "$MODE" --clip-work "$CLIP_WORK" --lang-work "$LANG_WORK" \
  --map-dir "$MAP_OUT" --report-dir "$REPORT_OUT" \
  --languages "${LANG_ARRAY[@]}" --methods "${METHOD_ARRAY[@]}" \
  --budget "$BUDGET" --map-seed "$MAP_SEED" --dim "${DIM:-128}" \
  --n-images "${NUM_IMAGES:-500}" --device "${DEVICE:-cuda}" \
  --batch-size "${BATCH_SIZE:-48}" --bootstrap "${BOOTSTRAP:-2000}"
echo "Done. Outputs: $REPORT_OUT"
