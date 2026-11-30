#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
CLIP_WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
ZH_MAP_DIR="${ZH_MAP_DIR:-$CLIP_WORK/results_clip_shared_d128_source_pool_bank_budget_50}"
OUT="${OUT:-/workspace/rosetta_multi30k_human_v1}"
DATA_DIR="${DATA_DIR:-$HERE/data}"
read -r -a BUDGETS_LIST <<< "${BUDGETS:-50 200 1000 5000}"
read -r -a SEEDS_LIST <<< "${SEEDS:-0 1 2}"
read -r -a METHODS_LIST <<< "${METHODS:-pairs_only text_only joint}"
if [[ ! -x "$PY" ]]; then
  echo "Python env $PY missing. First run visual_anchor/run_clip_native.sh to prepare the original environment." >&2
  exit 2
fi
if [[ ! -s "$ZH_MAP_DIR/report.json" || ! -s "$CLIP_WORK/features.npz" ]]; then
  echo "Missing original CLIP/Flickr8K Chinese training artifacts. Prepare existing visual_anchor 50-pair checkpoints first." >&2
  exit 2
fi
for method in "${METHODS_LIST[@]}"; do
  if [[ ! -s "$ZH_MAP_DIR/${method}_0.npz" ]]; then
    echo "Missing Chinese checkpoint: $ZH_MAP_DIR/${method}_0.npz" >&2
    exit 2
  fi
done
"$PY" -m py_compile "$HERE/fit_and_eval.py"
exec "$PY" -u "$HERE/fit_and_eval.py" \
  --clip-work "$CLIP_WORK" --zh-map-dir "$ZH_MAP_DIR" \
  --out "$OUT" --data-dir "$DATA_DIR" \
  --budgets "${BUDGETS_LIST[@]}" --seeds "${SEEDS_LIST[@]}" \
  --methods "${METHODS_LIST[@]}" --dim "${DIM:-128}" \
  --xm-count "${XM_COUNT:-1000}" --cifar-n "${CIFAR_N:--1}" \
  --batch-size "${ENCODE_BATCH:-32}" --batch "${OT_BATCH:-256}" \
  --iterations "${ITERATIONS:-20}" --clusters "${CLUSTERS:-20}" \
  --restarts "${RESTARTS:-5}" --bootstrap "${BOOTSTRAP:-1000}" \
  --device "${DEVICE:-cuda}"
