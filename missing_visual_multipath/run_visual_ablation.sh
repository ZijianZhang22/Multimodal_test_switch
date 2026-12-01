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
OUT="${OUT:-/workspace/fr_visual_pivot_ablation_seed0}"
read -r -a SEEDS_A <<< "${SEEDS:-0}"

if [[ ! -x "$PY" ]]; then
  echo "Missing Python environment: $PY" >&2
  exit 2
fi
for file in "$WORK/features.npz" "$LANG_WORK/fr_features.npz" "$LANG_WORK/de_features.npz" "$BASE_OUT/protocol.json"; do
  if [[ ! -s "$file" ]]; then
    echo "Required input missing: $file" >&2
    exit 2
  fi
done
echo "[1/2] Syntax and mathematical tests"
"$PY" -m py_compile "$HERE/ablate_visual_pivots.py" "$HERE/run.py" "$ROOT/xm3600_shared/image_anchor.py"
"$PY" -m unittest discover -s "$HERE/tests" -v
echo "[2/2] Five-way visual-supervision and prior=0 ablation"
exec "$PY" -u "$HERE/ablate_visual_pivots.py" \
  --work "$WORK" --language-work "$LANG_WORK" --base-out "$BASE_OUT" \
  --data-dir "$DATA_DIR" --out "$OUT" \
  --pivot-method "${PIVOT_METHOD:-joint}" \
  --pivot-image-pairs "${PIVOT_IMAGE_PAIRS:-200}" \
  --regularized-prior "${REGULARIZED_PRIOR:-0.02}" \
  --pivot-cross-weight "${PIVOT_CROSS_WEIGHT:-0.1}" \
  --pivot-joint-iterations "${PIVOT_JOINT_ITERATIONS:-5}" \
  --dim "${DIM:-128}" --zh-budget "${ZH_BUDGET:-50}" \
  --de-budget "${DE_BUDGET:-100}" \
  --fr-pairs "${FR_PAIRS:-50}" --cal-pairs "${CAL_PAIRS:-40}" \
  --seeds "${SEEDS_A[@]}" --bootstrap "${BOOTSTRAP:-500}" \
  --encode-batch "${ENCODE_BATCH:-24}" --device "${DEVICE:-cuda}"
