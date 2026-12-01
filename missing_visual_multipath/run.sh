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
OUT="${OUT:-/workspace/flickr_missing_visual_fr_d128}"
read -r -a SEEDS_A <<< "${SEEDS:-0}"
if [[ ! -x "$PY" ]]; then
  echo "Missing Python venv $PY; run the existing flickr8k_mt_joint/run.sh setup first" >&2
  exit 2
fi
if [[ ! -s "$WORK/features.npz" ]]; then
  echo "Missing original CLIP features: $WORK/features.npz" >&2
  exit 2
fi
if [[ ! -s "$BASE_OUT/protocol.json" ]]; then
  echo "Missing pretrained image-grounded ZH/DE maps at $BASE_OUT" >&2
  echo "Run flickr8k_mt_joint/run.sh with same SEEDS, DIM, BUDGETS first" >&2
  exit 2
fi
if [[ ! -s "$LANG_WORK/fr_features.npz" ]]; then
  echo "[1/3] Prepare synthetic French text features (NO image supervision)"
  "$PY" -u "$ROOT/multilingual_rosetta/prepare_languages.py" \
    --work "$WORK" --out "$LANG_WORK" --languages fr \
    --device "${DEVICE:-cuda}" --batch-size "${ENCODE_BATCH:-24}"
fi
echo "[2/3] Verify Python syntax and mathematical safety checks"
"$PY" -m py_compile "$HERE/run.py" "$HERE/missing_modal_ot.py"
"$PY" -m unittest discover -s "$HERE/tests" -v
echo "[3/3] Missing-image French multipath and trust-region OT experiment"
exec "$PY" -u "$HERE/run.py" \
  --work "$WORK" --language-work "$LANG_WORK" --base-out "$BASE_OUT" \
  --data-dir "$DATA_DIR" --out "$OUT" \
  --pivot-method "${PIVOT_METHOD:-joint}" \
  --pivot-condition "${PIVOT_CONDITION:-matched_joint}" \
  --pivot-image-pairs "${PIVOT_IMAGE_PAIRS:-200}" \
  --pivot-prior "${PIVOT_PRIOR:-0.02}" \
  --pivot-cross-weight "${PIVOT_CROSS_WEIGHT:-0.1}" \
  --pivot-joint-iterations "${PIVOT_JOINT_ITERATIONS:-5}" \
  --dim "${DIM:-128}" --zh-budget "${ZH_BUDGET:-50}" \
  --de-budget "${DE_BUDGET:-100}" \
  --fr-pairs "${FR_PAIRS:-50}" --cal-pairs "${CAL_PAIRS:-40}" \
  --seeds "${SEEDS_A[@]}" \
  --consistency "${CONSISTENCY:-0.1}" --prior "${PRIOR:-0.02}" \
  --iterations "${ITERATIONS:-8}" \
  --graph-max-drift "${GRAPH_MAX_DRIFT:-0.20}" \
  --gate-strength "${GATE_STRENGTH:-0.6}" \
  --ot-steps "${OT_STEPS:-2}" --ot-batch "${OT_BATCH:-192}" \
  --ot-epsilon "${OT_EPSILON:-0.08}" \
  --ot-sinkhorn-steps "${OT_SINKHORN_STEPS:-60}" \
  --ot-min-confidence "${OT_MIN_CONFIDENCE:-0.02}" \
  --ot-proximal-weight "${OT_PROXIMAL_WEIGHT:-0.05}" \
  --ot-max-drift "${OT_MAX_DRIFT:-0.08}" \
  --bootstrap "${BOOTSTRAP:-500}" \
  --encode-batch "${ENCODE_BATCH:-24}" --device "${DEVICE:-cuda}"
