#!/usr/bin/env bash
# One-command start from an EMPTY RunPod workspace after cloning this repository.
# Prepares native-CLIP Flickr features + Chinese b50 maps, then runs
# German human-paired Multi30K (b50/b100) -> independent XM3600 retrieval.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

CLIP_WORK="${CLIP_WORK:-$ROOT/visual_anchor/real_work_clip_native}"
BUDGETS="${BUDGETS:-50 100}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-pairs_only text_only joint joint_caption}"
XM_COUNT="${XM_COUNT:-0}"
OUT="${OUT:-/workspace/rosetta_multi30k_full_b50_100}"
DEVICE="${DEVICE:-cuda}"
DIM="${DIM:-128}"
ENCODE_BATCH="${ENCODE_BATCH:-24}"

if ! command -v python3 >/dev/null; then
  echo "ERROR: python3 not found. Use a RunPod PyTorch/CUDA image." >&2
  exit 2
fi
if ! command -v git >/dev/null; then
  echo "ERROR: git not found. Install git in this Pod image." >&2
  exit 2
fi
if [[ "$DEVICE" == "cuda" ]] && ! command -v nvidia-smi >/dev/null; then
  echo "ERROR: NVIDIA tools not found. Select a GPU PyTorch template (or set DEVICE=cpu)." >&2
  exit 2
fi

export HF_HOME="${HF_HOME:-/workspace/huggingface_cache}"
mkdir -p "$HF_HOME"

MAP_DIR="$CLIP_WORK/results_clip_shared_d${DIM}_source_pool_bank_budget_50"
read -r -a method_array <<< "$METHODS"
missing=()
for path in "$CLIP_WORK/features.npz" "$CLIP_WORK/model_revisions.json" "$MAP_DIR/report.json"; do
  [[ -s "$path" ]] || missing+=("$path")
done
for method in "${method_array[@]}"; do
  [[ -s "$MAP_DIR/${method}_0.npz" ]] || missing+=("$MAP_DIR/${method}_0.npz")
done
if (( ${#missing[@]} > 0 )); then
  echo "[1/2] Preparing original Flickr8K-CLIP features and Chinese 50-pair Rosetta maps..."
  printf '  need: %s\n' "${missing[@]}"
  WORK_DIR="$CLIP_WORK" BUDGETS=50 SEEDS=0 METHODS="$METHODS" \
    DIM="$DIM" PCA_MODE=shared ANCHOR_CENTERING=source_pool IMAGE_CENTERING=bank \
    DEVICE="$DEVICE" ENCODE_BATCH="$ENCODE_BATCH" \
    bash "$ROOT/visual_anchor/run_clip_native.sh"
else
  echo "[1/2] Reusing original CLIP features and all Chinese 50-pair maps."
fi

echo "[2/2] German human-paired Multi30K -> XM3600 retrieval..."
BUDGETS="$BUDGETS" SEEDS="$SEEDS" METHODS="$METHODS" \
  XM_COUNT="$XM_COUNT" OUT="$OUT" CLIP_WORK="$CLIP_WORK" \
  ZH_MAP_DIR="$MAP_DIR" DIM="$DIM" DEVICE="$DEVICE" \
  ENCODE_BATCH="$ENCODE_BATCH" \
  bash "$ROOT/multi30k_external/run_multi30k.sh"

echo
echo "Saved: $OUT/xm3600_retrieval.csv"
echo "Saved: $OUT/xm3600_paired_differences.csv"
