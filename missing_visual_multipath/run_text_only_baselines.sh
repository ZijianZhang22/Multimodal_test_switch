#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
LANG_WORK="${LANG_WORK:-$ROOT/multilingual_rosetta/work}"
BASE_OUT="${BASE_OUT:-/workspace/flickr8k_mt_joint_d128}"
REFERENCE="${REFERENCE:-/workspace/fr_wrong_image_control_v1/retrieval.csv}"
OUT="${OUT:-/workspace/fr_text_only_baselines_v1}"
read -r -a SEEDS_A <<< "${SEEDS:-0}"
read -r -a FR_BUDGETS_A <<< "${FR_BUDGETS:-50 350 850}"
read -r -a IMAGE_BUDGETS_A <<< "${IMAGE_BUDGETS:-200 400}"
for f in "$WORK/features.npz" "$LANG_WORK/fr_features.npz" "$LANG_WORK/de_features.npz" "$BASE_OUT/protocol.json" "$REFERENCE"; do
  [[ -s "$f" ]] || { echo "Missing input: $f" >&2; exit 2; }
done
[[ -x "$PY" ]] || { echo "Missing Python: $PY" >&2; exit 2; }
"$PY" -m py_compile "$HERE/add_text_only_baselines.py"
"$PY" -m unittest discover -s "$HERE/tests" -v
exec "$PY" -u "$HERE/add_text_only_baselines.py" \
  --work "$WORK" --language-work "$LANG_WORK" \
  --base-out "$BASE_OUT" --reference "$REFERENCE" --out "$OUT" \
  --pivot-method "${PIVOT_METHOD:-joint}" \
  --seeds "${SEEDS_A[@]}" --fr-budgets "${FR_BUDGETS_A[@]}" \
  --image-budgets "${IMAGE_BUDGETS_A[@]}" \
  --dim "${DIM:-128}" --zh-budget "${ZH_BUDGET:-50}" \
  --de-budget "${DE_BUDGET:-100}" --cal-pairs "${CAL_PAIRS:-40}" \
  --bootstrap "${BOOTSTRAP:-1000}"
