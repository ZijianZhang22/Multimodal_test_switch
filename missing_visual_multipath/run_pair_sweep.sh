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
OUT="${OUT:-/workspace/fr_pair_budget_sweep_v1}"
read -r -a SEEDS_A <<< "${SEEDS:-0}"
read -r -a FR_BUDGETS_A <<< "${FR_BUDGETS:-50 100 200 350 500 700 850}"
read -r -a IMAGE_BUDGETS_A <<< "${IMAGE_BUDGETS:-200 400}"
if [[ ! -x "$PY" ]]; then echo "Missing venv $PY" >&2; exit 2; fi
for file in "$WORK/features.npz" "$LANG_WORK/de_features.npz" \
            "$LANG_WORK/fr_features.npz" "$BASE_OUT/protocol.json"; do
  if [[ ! -s "$file" ]]; then echo "Missing input: $file" >&2; exit 2; fi
done
echo "[1/2] Python syntax and split nesting tests"
"$PY" -m py_compile "$HERE/sweep_pair_budgets.py"
"$PY" -m unittest discover -s "$HERE/tests" -v
echo "[2/2] Nested FR text pair x visual pair budget sweep"
exec "$PY" -u "$HERE/sweep_pair_budgets.py" \
  --work "$WORK" --language-work "$LANG_WORK" --base-out "$BASE_OUT" \
  --data-dir "$DATA_DIR" --out "$OUT" \
  --pivot-method "${PIVOT_METHOD:-joint}" \
  --dim "${DIM:-128}" \
  --zh-budget "${ZH_BUDGET:-50}" --de-budget "${DE_BUDGET:-100}" \
  --fr-budgets "${FR_BUDGETS_A[@]}" --cal-pairs "${CAL_PAIRS:-40}" \
  --image-budgets "${IMAGE_BUDGETS_A[@]}" \
  --pivot-prior "${PIVOT_PRIOR:-0.02}" \
  --pivot-cross-weight "${PIVOT_CROSS_WEIGHT:-0.1}" \
  --pivot-joint-iterations "${PIVOT_JOINT_ITERATIONS:-5}" \
  --seeds "${SEEDS_A[@]}" --bootstrap "${BOOTSTRAP:-250}" \
  --encode-batch "${ENCODE_BATCH:-24}" --device "${DEVICE:-cuda}"
