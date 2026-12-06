#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
VENV="$ROOT/.venv-rosetta-official"
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export ROSETTA_CODE_SHA=fdfad84ea488f29702a61a455be71622c4ff5d49
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv --system-site-packages "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -m pip install 'huggingface-hub==0.36.2' "unpaired-rosetta @ git+https://github.com/dominik-schnaus/unpaired-rosetta@${ROSETTA_CODE_SHA}"
"$PY" -u missing_visual_multipath/rosetta_official_bridge.py --self-test
exec "$PY" -u missing_visual_multipath/rosetta_official_bridge.py "$@"
