#!/usr/bin/env bash
# GPU runs: noisy-RM evaluation (paper baseline, simple control, TDM; seeds 1-5) and the Prob-IRM LSTM premise check.
#   bash run.sh test   # speed test only
#   bash run.sh main   # full runs; finished runs are skipped when restarted
# Requires a JAX installation with CUDA support (see ../../requirements.txt).
set -euo pipefail
cd "$(dirname "$0")"
python run.py "${1:-test}"
if [ "${1:-test}" = main ]; then bash run_lstm.sh; fi
echo "done"
