#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
OUT="${OUT:-/workspace/rosetta_xm3600_shared_v1}"
DATA_DIR="${DATA_DIR:-$HERE/data}"
read -r -a budgets <<< "${BUDGETS:-50 100}"
read -r -a seeds <<< "${SEEDS:-0 1 2}"
read -r -a methods <<< "${METHODS:-pairs_only text_only joint joint_caption}"
if [[ ! -x "$PY" ]]; then
  echo "Python venv not found: $PY" >&2
  echo "Prepare the environment with visual_anchor/run_clip_native.sh on a fresh Pod." >&2
  exit 2
fi
"$PY" -m py_compile "$HERE/run.py"
exec "$PY" -u "$HERE/run.py" \
  --data-dir "$DATA_DIR" --out "$OUT" \
  --budgets "${budgets[@]}" --seeds "${seeds[@]}" \
  --methods "${methods[@]}" \
  --eval-split "${EVAL_SPLIT:-val}" --split-seed "${SPLIT_SEED:-20261130}" \
  --dim "${DIM:-128}" --batch "${ENCODE_BATCH:-24}" \
  --ot-batch "${OT_BATCH:-256}" --iterations "${ITERATIONS:-20}" \
  --restarts "${RESTARTS:-5}" --clusters "${CLUSTERS:-20}" \
  --bootstrap "${BOOTSTRAP:-1000}" --device "${DEVICE:-cuda}"
