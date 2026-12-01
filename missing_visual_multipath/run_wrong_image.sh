#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
LANG_WORK="${LANG_WORK:-$ROOT/multilingual_rosetta/work}"
BASE_OUT="${BASE_OUT:-/workspace/flickr8k_mt_joint_d128}"
DATA_DIR="${DATA_DIR:-$ROOT/flickr8k_mt_joint/data}"
REFERENCE="${REFERENCE:-/workspace/fr_pair_budget_sweep_extended/retrieval.csv}"
OUT="${OUT:-/workspace/fr_wrong_image_control_v1}"
read -r -a SEEDS_A <<< "${SEEDS:-0}"
read -r -a FR_BUDGETS_A <<< "${FR_BUDGETS:-50 350 850}"
read -r -a IMAGE_BUDGETS_A <<< "${IMAGE_BUDGETS:-200 400}"
for f in "$WORK/features.npz" "$LANG_WORK/fr_features.npz" \
  "$LANG_WORK/de_features.npz" "$BASE_OUT/protocol.json" "$REFERENCE"; do
  [[ -s "$f" ]] || { echo "Missing input: $f" >&2; exit 2; }
done
[[ -x "$PY" ]] || { echo "Missing Python: $PY" >&2; exit 2; }
"$PY" -m py_compile "$HERE/shuffle_image_ablation.py" "$HERE/wrong_image_math.py"
"$PY" -m unittest discover -s "$HERE/tests" -v
exec "$PY" -u "$HERE/shuffle_image_ablation.py" \
  --work "$WORK" --language-work "$LANG_WORK" --base-out "$BASE_OUT" \
  --data-dir "$DATA_DIR" --reference "$REFERENCE" --out "$OUT" \
  --seeds "${SEEDS_A[@]}" --fr-budgets "${FR_BUDGETS_A[@]}" \
  --image-budgets "${IMAGE_BUDGETS_A[@]}" \
  --shuffles "${SHUFFLES:-5}" --bootstrap "${BOOTSTRAP:-250}" \
  --pivot-prior "${PIVOT_PRIOR:-0.02}" \
  --pivot-cross-weight "${PIVOT_CROSS_WEIGHT:-0.1}" \
  --pivot-joint-iterations "${PIVOT_JOINT_ITERATIONS:-5}" \
  --pivot-method "${PIVOT_METHOD:-joint}" \
  --dim "${DIM:-128}" --zh-budget "${ZH_BUDGET:-50}" \
  --de-budget "${DE_BUDGET:-100}" --cal-pairs "${CAL_PAIRS:-40}" \
  --encode-batch "${ENCODE_BATCH:-24}" --device "${DEVICE:-cuda}"
