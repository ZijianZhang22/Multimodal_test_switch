#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_OUT="${EXPERIMENT_ROOT:-/workspace/flickr8k_mt_joint_sweep_v1}"
read -r -a DIMS_A <<< "${DIMS:-32 64 128}"
for dim in "${DIMS_A[@]}"; do
  echo "==== Flickr8K-CN synthetic DE | dim=$dim ===="
  DIM="$dim" OUT="$ROOT_OUT/d${dim}" \
  IMAGE_PAIRS="${IMAGE_PAIRS:-50 100 200}" \
  BUDGETS="${BUDGETS:-50 100}" \
  SEEDS="${SEEDS:-0 1 2}" \
  bash "$HERE/run.sh"
done
