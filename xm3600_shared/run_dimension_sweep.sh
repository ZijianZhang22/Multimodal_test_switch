#!/usr/bin/env bash
# Dimension sweep uses fresh train-only PCA/mappings per dimension.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/workspace/xm3600_dim_image_sweep_v2}"
DATA_DIR="${DATA_DIR:-$HERE/data}"
read -r -a dims <<< "${DIMS:-32 64 128}"
read -r -a frames <<< "${PIVOT_FRAMES:-local common}"
for dim in "${dims[@]}"; do
  if ! [[ "$dim" =~ ^[0-9]+$ ]] || (( dim < 2 || dim > 512 )); then
    echo "Invalid dimension: $dim" >&2
    exit 2
  fi
done
mkdir -p "$EXPERIMENT_ROOT"
for dim in "${dims[@]}"; do
  for frame in "${frames[@]}"; do
    case "$frame" in local|common) ;; *) echo "Bad pivot frame: $frame" >&2; exit 2;; esac
    echo "===== XM3600 dimension $dim / frame $frame ====="
    BASE_OUT="$EXPERIMENT_ROOT/d${dim}/baseline" \
    OUT="$EXPERIMENT_ROOT/d${dim}/image_anchor_${frame}" \
    DATA_DIR="$DATA_DIR" DIM="$dim" \
    BUDGETS="${BUDGETS:-50 100}" IMAGE_PAIRS="${IMAGE_PAIRS:-50 100 200}" \
    SEEDS="${SEEDS:-0 1 2}" \
    METHODS="${METHODS:-pairs_only text_only joint joint_caption}" \
    EVAL_SPLIT="${EVAL_SPLIT:-val}" \
    PRIOR="${PRIOR:-0.02}" PIVOT_FRAME="$frame" \
    JOINT_CROSS_WEIGHT="${JOINT_CROSS_WEIGHT:-0.1}" \
    JOINT_ITERATIONS="${JOINT_ITERATIONS:-5}" \
    BOOTSTRAP="${BOOTSTRAP:-500}" \
    bash "$HERE/run_image_anchor.sh"
  done
done
python_bin="${PY:-$HERE/../visual_anchor/.venv-real/bin/python}"
"$python_bin" "$HERE/summarize_dimension_sweep.py" \
  --root "$EXPERIMENT_ROOT" --split "${EVAL_SPLIT:-val}"
