#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/ytshi/.conda/envs/GeneExp/bin/python}"
RUN_DIR="${RUN_DIR:-/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/baseline_auxloss}"
DEVICE="${DEVICE:-cpu}"
SPLIT="${SPLIT:-test}"
NUM_EXAMPLES_PER_GROUP="${NUM_EXAMPLES_PER_GROUP:-8}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
WINDOW_SIZE="${WINDOW_SIZE:-512}"
WINDOW_STRIDE="${WINDOW_STRIDE:-256}"
CENTER_LEN="${CENTER_LEN:-2000}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

"${PYTHON_BIN}" tools/attribution_analysis/run_test_attribution.py \
  --run-dir "${RUN_DIR}" \
  --device "${DEVICE}" \
  --split "${SPLIT}" \
  --num-examples-per-group "${NUM_EXAMPLES_PER_GROUP}" \
  --max-samples "${MAX_SAMPLES}" \
  --window-size "${WINDOW_SIZE}" \
  --window-stride "${WINDOW_STRIDE}" \
  --center-len "${CENTER_LEN}"
