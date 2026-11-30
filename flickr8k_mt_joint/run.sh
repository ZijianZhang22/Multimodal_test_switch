#!/usr/bin/env bash
# Flickr8K-CN / NLLB German: shared-image two-map experiment.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
LANG_WORK="${LANG_WORK:-$ROOT/multilingual_rosetta/work}"
PY="${PY:-$ROOT/visual_anchor/.venv-real/bin/python}"
DATA_DIR="${DATA_DIR:-$ROOT/flickr8k_mt_joint/data}"
OUT="${OUT:-/workspace/flickr8k_mt_joint_d128}"
read -r -a BUDGETS_A <<< "${BUDGETS:-50 100}"
read -r -a IMAGE_PAIRS_A <<< "${IMAGE_PAIRS:-50 100 200}"
read -r -a SEEDS_A <<< "${SEEDS:-0}"
read -r -a METHODS_A <<< "${METHODS:-pairs_only text_only joint joint_caption}"
if [[ ! -s "$WORK/features.npz" || ! -s "$WORK/model_revisions.json" ]]; then
  echo "[setup] Original Flickr8K-CN native CLIP features missing; preparing..."
  WORK_DIR="$WORK" BUDGETS=50 SEEDS=0 \
  METHODS='pairs_only text_only joint joint_caption' \
  DIM=128 DEVICE="${DEVICE:-cuda}" \
    bash "$ROOT/visual_anchor/run_clip_native.sh"
fi
if [[ ! -x "$PY" ]]; then
  echo "[setup] Creating Python environment"
  python3 -m venv --system-site-packages "$ROOT/visual_anchor/.venv-real"
  PY="$ROOT/visual_anchor/.venv-real/bin/python"
  "$PY" -m pip install -r "$ROOT/visual_anchor/requirements_real.txt" \
                        -r "$ROOT/visual_anchor/requirements_rosetta.txt"
  "$PY" -m pip install \
    'unpaired-rosetta @ git+https://github.com/dominik-schnaus/unpaired-rosetta@fdfad84ea488f29702a61a455be71622c4ff5d49'
fi
if [[ ! -s "$LANG_WORK/de_features.npz" ]]; then
  echo "[setup] NLLB English->German translations and frozen German features"
  "$PY" -u "$ROOT/multilingual_rosetta/prepare_languages.py" \
    --work "$WORK" --out "$LANG_WORK" --languages de \
    --device "${DEVICE:-cuda}" --batch-size "${ENCODE_BATCH:-24}"
fi
"$PY" -m py_compile "$HERE/run.py"
"$PY" -m unittest discover -s "$HERE/tests" -v
echo "[run] Flickr8K-CN human Chinese + machine-translated German"
exec "$PY" -u "$HERE/run.py" \
  --work "$WORK" --language-work "$LANG_WORK" \
  --data-dir "$DATA_DIR" --out "$OUT" \
  --budgets "${BUDGETS_A[@]}" --image-pairs "${IMAGE_PAIRS_A[@]}" \
  --seeds "${SEEDS_A[@]}" --methods "${METHODS_A[@]}" \
  --zh-budget "${ZH_BUDGET:-50}" --dim "${DIM:-128}" \
  --encode-batch "${ENCODE_BATCH:-24}" \
  --ot-batch "${OT_BATCH:-256}" --iterations "${ITERATIONS:-20}" \
  --restarts "${RESTARTS:-5}" --clusters "${CLUSTERS:-20}" \
  --prior "${PRIOR:-0.02}" --cross-weight "${CROSS_WEIGHT:-0.1}" \
  --joint-iterations "${JOINT_ITERATIONS:-5}" \
  --bootstrap "${BOOTSTRAP:-400}" --device "${DEVICE:-cuda}"
