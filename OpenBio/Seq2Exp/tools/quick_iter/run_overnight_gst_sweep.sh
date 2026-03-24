#!/usr/bin/env bash
set -euo pipefail

# GST 夜间自动 sweep（单卡串行）
# 只依赖 tools/quick_iter 下脚本，不改训练主逻辑。

PYTHON_BIN="python"
GPU_IDS="7"
RUN_ROOT="outputs/quick_iter"
DATA_FOLDER="/data1/ytshi/GeneExp"
CELL_TYPE="GM12878"
EXPR_TYPE="CAGE"
SINGLE_CV="11"

MAX_STEPS="200"
VAL_CHECK_INTERVAL="10"
LIMIT_TRAIN_BATCHES="200"
LIMIT_VAL_BATCHES="0.1"
LIMIT_TEST_BATCHES="0.1"
WINDOW_SIZE="20"
NUM_BINS="10"
PRINT_EVERY="10"

BASELINE_TEST_MSE="6.065195560455322"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

STAMP="$(date +%Y%m%d_%H%M%S)"
MANIFEST_PATH="${RUN_ROOT}/gst_overnight_${STAMP}_manifest.json"

echo "[Overnight] repo=${REPO_ROOT}"
echo "[Overnight] python=${PYTHON_BIN}"
echo "[Overnight] cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "[Overnight] run_root=${RUN_ROOT}"
echo "[Overnight] manifest=${MANIFEST_PATH}"

"${PYTHON_BIN}" tools/quick_iter/run_gst_sweep.py \
  --python-bin "${PYTHON_BIN}" \
  --gpu-ids "${GPU_IDS}" \
  --run-root "${RUN_ROOT}" \
  --run-prefix "gst_overnight" \
  --manifest-out "${MANIFEST_PATH}" \
  --single-cv "${SINGLE_CV}" \
  --task-config "gene_pred" \
  --expr-type "${EXPR_TYPE}" \
  --cell-type "${CELL_TYPE}" \
  --data-folder "${DATA_FOLDER}" \
  --batch-size 1 \
  --batch-size-eval 1 \
  --max-steps "${MAX_STEPS}" \
  --val-check-interval "${VAL_CHECK_INTERVAL}" \
  --limit-train-batches "${LIMIT_TRAIN_BATCHES}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES}" \
  --limit-test-batches "${LIMIT_TEST_BATCHES}" \
  --window-size "${WINDOW_SIZE}" \
  --num-bins "${NUM_BINS}" \
  --print-every "${PRINT_EVERY}"

"${PYTHON_BIN}" tools/quick_iter/analyze_gst_sweep.py \
  --manifest "${MANIFEST_PATH}" \
  --run-root "${RUN_ROOT}" \
  --summary-csv "${RUN_ROOT}/overnight_summary.csv" \
  --summary-md "${RUN_ROOT}/overnight_summary.md" \
  --baseline-test-mse "${BASELINE_TEST_MSE}"

echo "[Overnight] done. 查看:"
echo "  - ${RUN_ROOT}/overnight_summary.csv"
echo "  - ${RUN_ROOT}/overnight_summary.md"
