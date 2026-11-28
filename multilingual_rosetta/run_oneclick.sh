#!/usr/bin/env bash
# No generative VLM or VQA: frozen encoders + Rosetta/3 + paired retrieval evaluation.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
LANG_WORK="${LANG_WORK:-$HERE/work}"
OUT="${OUT:-$HERE/outputs/pivot_pilot}"
DIM="${DIM:-128}"
read -r -a LANGS <<< "${LANGUAGES:-zh de}"
read -r -a BUDGET_LIST <<< "${BUDGETS:-50}"
read -r -a SEED_LIST <<< "${SEEDS:-0}"
read -r -a METHODS_LIST <<< "${METHODS:-pairs_only text_only joint joint_caption joint_noise}"
if [[ ! -x "$PY" ]]; then
  echo 'Original visual_anchor environment missing; creating using its existing requirements.'
  python3 -m venv --system-site-packages "$ROOT/visual_anchor/.venv-real"
  PY="$ROOT/visual_anchor/.venv-real/bin/python"
fi
"$PY" -m pip install -r "$ROOT/visual_anchor/requirements_real.txt" -r "$ROOT/visual_anchor/requirements_rosetta.txt"
"$PY" -m pip install 'unpaired-rosetta @ git+https://github.com/dominik-schnaus/unpaired-rosetta@fdfad84ea488f29702a61a455be71622c4ff5d49'
"$PY" -m unittest discover -s "$HERE/tests" -v
if [[ ! -s "$WORK/features.npz" ]]; then
  echo 'Missing original Flickr8K-CLIP data. Running original feature pipeline ...'
  env WORK_DIR="$WORK" BUDGETS=50 SEEDS=0 METHODS='text_only joint' DIM="$DIM" \
    bash "$ROOT/visual_anchor/run_clip_native.sh"
fi
if [[ ! -s "$WORK/model_revisions.json" ]]; then echo 'Missing encoder lock in CLIP_WORK' >&2;exit 2;fi
NEW_LANGS=()
for lang in "${LANGS[@]}";do
  case "$lang" in
    zh) ;;
    de|fr) NEW_LANGS+=("$lang") ;;
    *) echo "Unsupported language: $lang (zh/de/fr)" >&2;exit 2 ;;
  esac
done
if (( ${#NEW_LANGS[@]} > 0 ));then
  "$PY" -u "$HERE/prepare_languages.py" --work "$WORK" --out "$LANG_WORK" \
    --languages "${NEW_LANGS[@]}" --device "${DEVICE:-cuda}" \
    --batch-size "${ENCODE_BATCH:-24}"
fi
if [[ "${RUN_ALIGNMENT:-1}" == "1" ]]; then
  "$PY" -u "$HERE/run.py" --work "$WORK" --language-dir "$LANG_WORK" --out "$OUT" \
    --languages "${LANGS[@]}" --budgets "${BUDGET_LIST[@]}" \
    --seeds "${SEED_LIST[@]}" --methods "${METHODS_LIST[@]}" \
    --dim "$DIM" --clusters "${CLUSTERS:-20}" --restarts "${RESTARTS:-5}" \
    --batch "${BATCH:-256}" --iterations "${ITERATIONS:-20}" \
    --workers "${WORKERS:-1}" --bootstrap "${BOOTSTRAP:-1000}" \
    --original-map-dir "${ORIGINAL_MAP_DIR:-$WORK/results_clip_shared_d128_source_pool_bank_budget_50}"
fi
if [[ "${RUN_STEERING:-1}" == "1" ]]; then
  read -r -a ALPHAS_LIST <<< "${STEERING_ALPHAS:-0.15 0.30}"
  read -r -a STYLES_LIST <<< "${STEERING_STYLES:-global local local_shuffled}"
  "$PY" -u "$HERE/evaluate_steering.py" --work "$WORK" --language-dir "$LANG_WORK" --out "$OUT" \
    --languages "${LANGS[@]}" --budgets "${BUDGET_LIST[@]}" \
    --seeds "${SEED_LIST[@]}" --methods "${METHODS_LIST[@]}" \
    --dim "$DIM" --alphas "${ALPHAS_LIST[@]}" --styles "${STYLES_LIST[@]}" \
    --cap "${STEERING_CAP:-0.20}" --temperature "${STEERING_TEMP:-0.10}" \
    --top-k "${STEERING_TOPK:-5}" --bootstrap "${BOOTSTRAP:-1000}"
fi