#!/usr/bin/env bash
# Reuse the existing Flickr8K French missing-visual pipeline at multiple PCA dimensions.
# FR_BUDGETS are per path (FR-ZH and FR-DE), not total.
# Usage: nohup bash missing_visual_multipath/run_dim_sweep.sh > /workspace/rosetta_dim_sweep.log 2>&1 &
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO"

ROOT="${EXPERIMENT_ROOT:-/workspace/rosetta_dim_sweep_v1}"
mkdir -p "$ROOT"
ROOT="$(cd "$ROOT" && pwd)"
export PY="${PY:-$REPO/visual_anchor/.venv-real/bin/python}"
export CLIP_WORK="${CLIP_WORK:-$REPO/visual_anchor/real_work_clip_native}"
export LANG_WORK="${LANG_WORK:-$REPO/multilingual_rosetta/work}"
export DATA_DIR="${DATA_DIR:-$REPO/flickr8k_mt_joint/data}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export SEEDS="${SEEDS:-0}"
export FR_BUDGETS="${FR_BUDGETS:-50 350 850}"
export IMAGE_BUDGETS="${IMAGE_BUDGETS:-400}"
export ZH_BUDGET="${ZH_BUDGET:-50}"
export DE_BUDGET="${DE_BUDGET:-100}"
export CAL_PAIRS="${CAL_PAIRS:-40}"
export PIVOT_METHOD=joint
export PIVOT_PRIOR="${PIVOT_PRIOR:-0.02}"
export PIVOT_CROSS_WEIGHT="${PIVOT_CROSS_WEIGHT:-0.1}"
export PIVOT_JOINT_ITERATIONS="${PIVOT_JOINT_ITERATIONS:-5}"
export BOOTSTRAP="${BOOTSTRAP:-250}"
export SHUFFLES="${SHUFFLES:-5}"
export DEVICE="${DEVICE:-cuda}"
export DIMS="${DIMS:-128 256 384 512}"

[[ -x "$PY" ]] || { echo "Missing Python environment: $PY" >&2; exit 2; }
for f in "$CLIP_WORK/features.npz" "$CLIP_WORK/model_revisions.json" \
         "$LANG_WORK/fr_features.npz" "$LANG_WORK/de_features.npz"; do
    [[ -s "$f" ]] || { echo "Missing cached input: $f" >&2; exit 2; }
done

# Record provenance without overwriting a different experiment's configuration.
"$PY" - "$ROOT" <<'PYCODE'
import json, os, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
keys = ("DIMS", "SEEDS", "FR_BUDGETS", "IMAGE_BUDGETS", "ZH_BUDGET", "DE_BUDGET",
        "CAL_PAIRS", "PIVOT_METHOD", "PIVOT_PRIOR", "PIVOT_CROSS_WEIGHT",
        "PIVOT_JOINT_ITERATIONS", "BOOTSTRAP", "SHUFFLES", "DEVICE",
        "CLIP_WORK", "LANG_WORK", "DATA_DIR")
record = {k: os.environ[k] for k in keys}
record["commit"] = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
p = root / "sweep_config.json"
if p.exists() and json.loads(p.read_text()) != record:
    raise SystemExit("Sweep configuration changed. Choose a new EXPERIMENT_ROOT.")
p.write_text(json.dumps(record, indent=2) + "\n")
(root / "commit.txt").write_text(record["commit"] + "\n")
(root / "git_status.txt").write_text(subprocess.check_output(["git","status","--short"],text=True))
PYCODE

# The existing split reserves independent ZH/DE anchors and calibration IDs.
# Validate budget and raw widths before launching expensive pivot training.
MAX_DIM=$("$PY" - <<'PYCODE'
import os, numpy as np
from pathlib import Path
work = Path(os.environ["CLIP_WORK"])
lang = Path(os.environ["LANG_WORK"])
with np.load(work/"features.npz", allow_pickle=False) as d, \
     np.load(lang/"fr_features.npz", allow_pickle=False) as f, \
     np.load(lang/"de_features.npz", allow_pickle=False) as g:
    n = len(d["l_pair"])
    pool = len(d["l_pool"])
    reserved = int(os.environ["ZH_BUDGET"])+int(os.environ["DE_BUDGET"])
    cal = int(os.environ["CAL_PAIRS"])
    if n-reserved < 2*(350+cal):
        raise SystemExit("Original training pool cannot preserve the 350-pair reference split")
    maximum = (n-reserved-2*cal)//2 + pool//2
    budgets = list(map(int, os.environ["FR_BUDGETS"].split()))
    if not budgets or min(budgets)<50 or max(budgets)>maximum:
        raise SystemExit(f"FR_BUDGETS must be within 50..{maximum} per path")
    widths = [d[k].shape[1] for k in ("l_pair","e_pair","e_fit","i_bank")]
    widths += [f["l_pair"].shape[1], g["l_pair"].shape[1]]
    # Strict text-only PCA is fitted on e_fit. PCA may impose a lower actual rank.
    print(min(*widths, n, len(d["e_fit"])-1, n+pool-1))
PYCODE
)
echo "Maximum feasible width (before numerical-rank check): $MAX_DIM"

summarize() {
    "$PY" - "$ROOT" <<'PYCODE'
import csv, pathlib, sys
root = pathlib.Path(sys.argv[1])
rows = []
for p in sorted(root.glob("d*/text_only/comparison.csv")):
    if not (p.parent.parent/"COMPLETE").exists():
        continue
    with p.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append({"dim":int(p.parent.parent.name[1:]), **row})
if not rows:
    return_code = 0
    sys.exit(return_code)
rows.sort(key=lambda r: (r["dim"],int(r["seed"]),int(r["fr_pairs_per_path"]),r["condition"]))
fields = list(dict.fromkeys(k for row in rows for k in row))
with (root/"french_image_summary.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print("Summary:",root/"french_image_summary.csv",flush=True)
print("dim seed FR/path condition R@1% R@5% R@10%")
for r in rows:
    print(r["dim"],r["seed"],r["fr_pairs_per_path"],r["condition"],
          *(f"{100*float(r[m]):.2f}" for m in ("R@1","R@5","R@10")))
PYCODE
}

ran=0
for D in $DIMS; do
    [[ "$D" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid dimension: $D" >&2; exit 2; }
    if (( D > MAX_DIM )); then
        echo "Skipping dimension $D: exceeds available raw width/training count"
        continue
    fi
    ran=1
    export DIM="$D"
    BASE="$ROOT/d${D}/pivot_maps"
    SWEEP="$ROOT/d${D}/pair_sweep"
    WRONG="$ROOT/d${D}/wrong_image"
    TEXT="$ROOT/d${D}/text_only"
    mkdir -p "$ROOT/d${D}"
    if [[ -s "$TEXT/comparison.csv" && -f "$ROOT/d${D}/COMPLETE" ]]; then
        echo "Already completed dimension $D"
        continue
    fi
    echo "========== DIM $D =========="
    BUDGETS="$DE_BUDGET" IMAGE_PAIRS="$IMAGE_BUDGETS" METHODS="joint text_only" \
        PRIOR="$PIVOT_PRIOR" CROSS_WEIGHT="$PIVOT_CROSS_WEIGHT" \
        JOINT_ITERATIONS="$PIVOT_JOINT_ITERATIONS" OUT="$BASE" \
        bash flickr8k_mt_joint/run.sh
    BASE_OUT="$BASE" OUT="$SWEEP" bash "$HERE/run_pair_sweep.sh"
    BASE_OUT="$BASE" REFERENCE="$SWEEP/retrieval.csv" OUT="$WRONG" \
        bash "$HERE/run_wrong_image.sh"
    BASE_OUT="$BASE" REFERENCE="$WRONG/retrieval.csv" OUT="$TEXT" \
        bash "$HERE/run_text_only_baselines.sh"
    [[ -s "$TEXT/comparison.csv" ]]
    touch "$ROOT/d${D}/COMPLETE"
    summarize
done
(( ran == 1 )) || { echo "No supported requested dimensions" >&2; exit 2; }
summarize
echo "ALL SUPPORTED DIMENSIONS COMPLETE: $ROOT"
