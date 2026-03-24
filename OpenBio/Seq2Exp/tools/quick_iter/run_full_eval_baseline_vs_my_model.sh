#!/usr/bin/env bash
set -euo pipefail

# baseline（BiMambaMIRNP）vs 你的当前最优模型（pre4_post2）
# 统一设置：
# - 训练 200 steps
# - 全量 val/test（1.0）
# - 前台运行，便于直接看进度

PYTHON_BIN="${PYTHON_BIN:-/home/ytshi/.conda/envs/GeneExp/bin/python}"
GPU_IDS="${GPU_IDS:-7}"
RUN_ROOT="${RUN_ROOT:-outputs/quick_iter}"

MAX_STEPS="${MAX_STEPS:-200}"
LIMIT_TRAIN_BATCHES="${LIMIT_TRAIN_BATCHES:-200}"
LIMIT_VAL_BATCHES="${LIMIT_VAL_BATCHES:-1.0}"
LIMIT_TEST_BATCHES="${LIMIT_TEST_BATCHES:-1.0}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-10}"

WINDOW_SIZE="${WINDOW_SIZE:-20}"
NUM_BINS="${NUM_BINS:-10}"
PRINT_EVERY="${PRINT_EVERY:-10}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

TS="$(date +%Y%m%d_%H%M%S)"
BASELINE_RUN_NAME="full_baseline_bimamba_${TS}"
MYMODEL_RUN_NAME="full_my_model_pre4_post2_${TS}"

echo "[Info] repo=${REPO_ROOT}"
echo "[Info] python=${PYTHON_BIN}"
echo "[Info] cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "[Info] run_root=${RUN_ROOT}"
echo "[Info] max_steps=${MAX_STEPS} limit_train=${LIMIT_TRAIN_BATCHES} limit_val=${LIMIT_VAL_BATCHES} limit_test=${LIMIT_TEST_BATCHES}"

echo
echo "[Run-1] Baseline (BiMambaMIRNP + extract_rationale)"
"${PYTHON_BIN}" tools/quick_iter/run_quick_experiment.py \
  --python-bin "${PYTHON_BIN}" \
  --run-root "${RUN_ROOT}" \
  --run-name "${BASELINE_RUN_NAME}" \
  --max-steps "${MAX_STEPS}" \
  --val-check-interval "${VAL_CHECK_INTERVAL}" \
  --limit-train-batches "${LIMIT_TRAIN_BATCHES}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES}" \
  --limit-test-batches "${LIMIT_TEST_BATCHES}" \
  --window-size "${WINDOW_SIZE}" \
  --num-bins "${NUM_BINS}" \
  --print-every "${PRINT_EVERY}" \
  --overrides \
    "experiment=hg38/gene_express" \
    "model=gene_express_bimamba_MI_RNP" \
    "task=extract_rationale" \
    "train.single_CV=11" \
    "dataset.expr_type=CAGE" \
    "dataset.cell_type=GM12878" \
    "dataset.data_folder=/data1/ytshi/GeneExp" \
    "dataset.batch_size=1" \
    "dataset.batch_size_eval=1" \
    "task.loss.kl_loss_weight=0.01" \
    "model.config.prior_scale_factor=10.0" \
    "model.config.marginal_mean=0.1" \
    "model.config.beta_min=1"

echo
echo "[Run-2] MyModel best (GenomicSpanTokenizer pre4_post2 + gene_pred)"
"${PYTHON_BIN}" tools/quick_iter/run_quick_experiment.py \
  --python-bin "${PYTHON_BIN}" \
  --run-root "${RUN_ROOT}" \
  --run-name "${MYMODEL_RUN_NAME}" \
  --max-steps "${MAX_STEPS}" \
  --val-check-interval "${VAL_CHECK_INTERVAL}" \
  --limit-train-batches "${LIMIT_TRAIN_BATCHES}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES}" \
  --limit-test-batches "${LIMIT_TEST_BATCHES}" \
  --window-size "${WINDOW_SIZE}" \
  --num-bins "${NUM_BINS}" \
  --print-every "${PRINT_EVERY}" \
  --overrides \
    "experiment=hg38/gene_express" \
    "model=genomic_span_tokenizer" \
    "task=gene_pred" \
    "train.single_CV=11" \
    "dataset.expr_type=CAGE" \
    "dataset.cell_type=GM12878" \
    "dataset.data_folder=/data1/ytshi/GeneExp" \
    "dataset.batch_size=1" \
    "dataset.batch_size_eval=1" \
    "model.post_token_backbone=caduceus" \
    "+model.post_token_backbone_layers=2" \
    "model.pre_token_backbone.config.n_layer=4"

echo
echo "[Done] Baseline run dir: ${RUN_ROOT}/${BASELINE_RUN_NAME}"
echo "[Done] MyModel run dir: ${RUN_ROOT}/${MYMODEL_RUN_NAME}"
