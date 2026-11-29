#!/usr/bin/env bash
# Two source Chinese pools x two query styles; no VLM training.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
EXTRA="${EXTRA:-$HERE/work/zh_shift_extra.npz}"
OUT="${OUT:-/workspace/rosetta_zh_source_shift_v1}"
read -r -a BUDGET_LIST <<< "${BUDGETS:-25 50 100}"
read -r -a SEED_LIST <<< "${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
[[ -x "$PY" ]] || { echo "Missing Python venv: $PY" >&2; exit 2; }
[[ -s "$WORK/features.npz" ]] || { echo "Missing original frozen feature set: $WORK/features.npz" >&2; exit 2; }
"$PY" -m unittest discover -s "$HERE/tests" -p 'test_zh_shift.py' -v
if [[ ! -s "$EXTRA" ]]; then
  "$PY" -u "$HERE/prepare_zh_shift.py" \
    --work "$WORK" --out "$EXTRA" \
    --device "${DEVICE:-cuda}" \
    --text-batch "${TEXT_BATCH:-64}" --image-batch "${IMAGE_BATCH:-24}"
else
  # This checks fingerprint/IDs before potentially expensive OT updates.
  "$PY" -u "$HERE/prepare_zh_shift.py" --work "$WORK" --out "$EXTRA"
fi
"$PY" -u "$HERE/run_zh_shift.py" \
  --work "$WORK" --extra "$EXTRA" --out "$OUT" \
  --budgets "${BUDGET_LIST[@]}" --seeds "${SEED_LIST[@]}" \
  --val-size "${VAL_SIZE:-200}" --val-seed "${VAL_SEED:-20261128}" \
  --dim "${DIM:-128}" --lambda-z "${LAMBDA_Z:-1.0}" \
  --initial-steps "${INITIAL_STEPS:-20}" --batch "${BATCH:-256}" \
  --bootstrap "${BOOTSTRAP:-1000}" --pca-protocol "${PCA_PROTOCOL:-legacy}"