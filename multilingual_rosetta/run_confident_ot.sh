#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
LANG_WORK="${LANG_WORK:-$HERE/work}"
OUT="${OUT:-/workspace/rosetta_confident_validation_v1}"
read -r -a LANGS <<< "${LANGUAGES:-zh de}"
read -r -a BUDGET_LIST <<< "${BUDGETS:-50}"
read -r -a SEED_LIST <<< "${SEEDS:-0}"
read -r -a FRACTIONS <<< "${CONF_FRACTIONS:-0.35 0.65}"
CAP_ARGS=()
if [[ -n "${MAX_W_CHANGE:-}" && "${MAX_W_CHANGE}" != none ]]; then
  CAP_ARGS=(--max-w-change "$MAX_W_CHANGE")
fi
[[ -x "$PY" ]] || { echo "Missing $PY (run multilingual_rosetta/run_oneclick.sh first)" >&2; exit 2; }
[[ -s "$WORK/features.npz" ]] || { echo "Missing $WORK/features.npz" >&2; exit 2; }
for lang in "${LANGS[@]}";do
  [[ "$lang" == zh || -s "$LANG_WORK/${lang}_features.npz" ]] || { echo "Missing $lang features in $LANG_WORK" >&2; exit 2; }
done
"$PY" -m unittest discover -s "$HERE/tests" -v
"$PY" -u "$HERE/run_confident_ot.py" \
  --work "$WORK" --language-dir "$LANG_WORK" --out "$OUT" \
  --languages "${LANGS[@]}" --budgets "${BUDGET_LIST[@]}" --seeds "${SEED_LIST[@]}" \
  --val-size "${VAL_SIZE:-200}" --val-seed "${VAL_SEED:-20261128}" \
  --fractions "${FRACTIONS[@]}" --dim "${DIM:-128}" --mode "${RUN_MODE:-all}" --batch "${BATCH:-256}" \
  --initial-steps "${INITIAL_STEPS:-20}" --extra-steps "${EXTRA_STEPS:-10}" \
  --self-rounds "${SELF_ROUNDS:-3}" --lambda-z "${LAMBDA_Z:-1.0}" \
  --temperature "${CONF_TEMPERATURE:-0.025}" --max-pseudo "${MAX_PSEUDO:-200}" \
  --pseudo-strength "${PSEUDO_STRENGTH:-1.0}" --bootstrap "${BOOTSTRAP:-400}" \
  "${CAP_ARGS[@]}"