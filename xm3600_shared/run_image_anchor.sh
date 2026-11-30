#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
BASE_OUT="${BASE_OUT:-/workspace/rosetta_xm3600_shared_baselines}"
OUT="${OUT:-/workspace/rosetta_xm3600_image_anchor}"
read -r -a budgets <<< "${BUDGETS:-50 100}"
read -r -a image_pairs <<< "${IMAGE_PAIRS:-50 100}"
read -r -a seeds <<< "${SEEDS:-0 1 2}"
read -r -a methods <<< "${METHODS:-pairs_only text_only joint joint_caption}"
if [[ ! -x "$PY" ]]; then
  echo "Missing $PY; prepare visual_anchor virtualenv first" >&2
  exit 2
fi
"$PY" -m py_compile "$HERE/run.py" "$HERE/image_anchor.py"
# Runs the existing same-dataset baseline once; checkpoint and feature caches
# are reused. The baseline also downloads XM3600 images and encodes them.
echo "[1/2] Preparing/reusing same-dataset XM3600 Rosetta3 baseline maps"
BUDGETS="${BUDGETS:-50 100}" SEEDS="${SEEDS:-0 1 2}" \
METHODS="${METHODS:-pairs_only text_only joint joint_caption}" EVAL_SPLIT="${EVAL_SPLIT:-val}" \
OUT="$BASE_OUT" DATA_DIR="${DATA_DIR:-$HERE/data}" \
DIM="${DIM:-128}" DEVICE="${DEVICE:-cuda}" \
bash "$HERE/run_oneclick.sh"

echo "[2/2] Evaluating true shared-image supervision vs independent shuffled-image controls"
"$PY" -u "$HERE/image_anchor.py" \
 --data-dir "${DATA_DIR:-$HERE/data}" --base-out "$BASE_OUT" --out "$OUT" \
 --budgets "${budgets[@]}" --image-pairs "${image_pairs[@]}" \
 --seeds "${seeds[@]}" --methods "${methods[@]}" \
 --eval-split "${EVAL_SPLIT:-val}" --split-seed "${SPLIT_SEED:-20261130}" \
 --dim "${DIM:-128}" --prior "${PRIOR:-0.02}" \
 --pivot-frame "${PIVOT_FRAME:-local}" \
 --joint-cross-weight "${JOINT_CROSS_WEIGHT:-0.1}" \
 --joint-iterations "${JOINT_ITERATIONS:-5}" \
 --bootstrap "${BOOTSTRAP:-1000}"
