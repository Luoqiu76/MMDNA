#!/usr/bin/env bash
set -euo pipefail

# 前台串行流程：
# A) baseline(auxloss) 校准收敛步数（全量 val/test）
# B) 自动推断 target_step（略高于收敛）
# C) baseline 与 my_model 在同一 target_step 下全量对比

PYTHON_BIN="${PYTHON_BIN:-/home/ytshi/.conda/envs/GeneExp/bin/python}"
GPU_IDS="${GPU_IDS:-7}"

MAX_CALIB_STEPS="${MAX_CALIB_STEPS:-2000}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-50}"
LIMIT_VAL_BATCHES="${LIMIT_VAL_BATCHES:-1.0}"
LIMIT_TEST_BATCHES="${LIMIT_TEST_BATCHES:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
BATCH_SIZE_EVAL="${BATCH_SIZE_EVAL:-1}"

IMPROVE_THRESHOLD="${IMPROVE_THRESHOLD:-0.005}"
PATIENCE_CHECKS="${PATIENCE_CHECKS:-4}"
STEP_MARGIN_RATIO="${STEP_MARGIN_RATIO:-1.10}"
ROUND_TO_STEP="${ROUND_TO_STEP:-50}"
MIN_TARGET_STEP="${MIN_TARGET_STEP:-200}"
MAX_TARGET_STEP="${MAX_TARGET_STEP:-2000}"

# 运行模式：
# DRY_RUN=1: 只做命令拼装检查，不训练
# SMOKE=1: 小规模走通（MAX_CALIB_STEPS 强制 200）
DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QI_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${QI_DIR}/../.." && pwd)"
RUN_ROOT="${REPO_ROOT}/outputs/quick_iter/convergence_compare"

cd "${REPO_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

if [[ "${SMOKE}" == "1" ]]; then
  MAX_CALIB_STEPS=200
  MAX_TARGET_STEP=200
  VAL_CHECK_INTERVAL=20
fi

LIMIT_TRAIN_BATCHES="${LIMIT_TRAIN_BATCHES:-${MAX_CALIB_STEPS}}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${RUN_ROOT}/${STAMP}"
mkdir -p "${RUN_DIR}"

STAGE_A_NAME="stageA_baseline_calib"
STAGE_C_BASE_NAME="stageC_baseline_final"
STAGE_C_MODEL_NAME="stageC_my_model_final"

STAGE_A_METRICS="${RUN_DIR}/${STAGE_A_NAME}/quick_loss_metrics.json"
DECISION_JSON="${RUN_DIR}/convergence_decision.json"
COMPARE_JSON="${RUN_DIR}/compare_summary.json"
COMPARE_MD="${RUN_DIR}/compare_summary.md"

echo "[Pipeline] repo=${REPO_ROOT}"
echo "[Pipeline] python=${PYTHON_BIN}"
echo "[Pipeline] cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "[Pipeline] run_dir=${RUN_DIR}"
echo "[Pipeline] dry_run=${DRY_RUN} smoke=${SMOKE}"
echo "[Pipeline] max_calib_steps=${MAX_CALIB_STEPS} val_check_interval=${VAL_CHECK_INTERVAL}"

EXTRA_DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  EXTRA_DRY_ARGS+=(--dry-run)
fi

echo
echo "[Stage A] Baseline(auxloss) calibration"
"${PYTHON_BIN}" "${QI_DIR}/run_quick_experiment.py" \
  --python-bin "${PYTHON_BIN}" \
  --run-root "${RUN_DIR}" \
  --run-name "${STAGE_A_NAME}" \
  --max-steps "${MAX_CALIB_STEPS}" \
  --val-check-interval "${VAL_CHECK_INTERVAL}" \
  --limit-train-batches "${LIMIT_TRAIN_BATCHES}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES}" \
  --limit-test-batches "${LIMIT_TEST_BATCHES}" \
  --window-size 20 \
  --num-bins 10 \
  --print-every 10 \
  --overrides \
    "experiment=hg38/gene_express" \
    "model=gene_express_bimamba_MI_RNP" \
    "task=extract_rationale" \
    "train.single_CV=11" \
    "dataset.expr_type=CAGE" \
    "dataset.cell_type=GM12878" \
    "dataset.data_folder=/data1/ytshi/GeneExp" \
    "dataset.batch_size=${BATCH_SIZE}" \
    "dataset.batch_size_eval=${BATCH_SIZE_EVAL}" \
    "task.loss.kl_loss_weight=0.01" \
    "model.config.prior_scale_factor=10.0" \
    "model.config.marginal_mean=0.1" \
    "model.config.beta_min=1" \
  "${EXTRA_DRY_ARGS[@]}"

if [[ "${DRY_RUN}" == "1" ]]; then
  TARGET_STEP=200
  echo "[Stage B] dry-run: skip convergence inference, use target_step=${TARGET_STEP}"
else
  echo
  echo "[Stage B] Infer convergence step"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/infer_convergence_step.py" \
    --metrics "${STAGE_A_METRICS}" \
    --output "${DECISION_JSON}" \
    --improve-threshold "${IMPROVE_THRESHOLD}" \
    --patience-checks "${PATIENCE_CHECKS}" \
    --step-margin-ratio "${STEP_MARGIN_RATIO}" \
    --round-to "${ROUND_TO_STEP}" \
    --min-step "${MIN_TARGET_STEP}" \
    --max-step "${MAX_TARGET_STEP}"

  TARGET_STEP="$("${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
p = Path(r"${DECISION_JSON}")
d = json.loads(p.read_text(encoding="utf-8"))
print(int(d["target_step"]))
PY
)"
fi

echo "[Stage C] target_step=${TARGET_STEP}"

echo
echo "[Stage C-1] Baseline(auxloss) final run"
"${PYTHON_BIN}" "${QI_DIR}/run_quick_experiment.py" \
  --python-bin "${PYTHON_BIN}" \
  --run-root "${RUN_DIR}" \
  --run-name "${STAGE_C_BASE_NAME}" \
  --max-steps "${TARGET_STEP}" \
  --val-check-interval "${VAL_CHECK_INTERVAL}" \
  --limit-train-batches "${TARGET_STEP}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES}" \
  --limit-test-batches "${LIMIT_TEST_BATCHES}" \
  --window-size 20 \
  --num-bins 10 \
  --print-every 10 \
  --overrides \
    "experiment=hg38/gene_express" \
    "model=gene_express_bimamba_MI_RNP" \
    "task=extract_rationale" \
    "train.single_CV=11" \
    "dataset.expr_type=CAGE" \
    "dataset.cell_type=GM12878" \
    "dataset.data_folder=/data1/ytshi/GeneExp" \
    "dataset.batch_size=${BATCH_SIZE}" \
    "dataset.batch_size_eval=${BATCH_SIZE_EVAL}" \
    "task.loss.kl_loss_weight=0.01" \
    "model.config.prior_scale_factor=10.0" \
    "model.config.marginal_mean=0.1" \
    "model.config.beta_min=1" \
  "${EXTRA_DRY_ARGS[@]}"

echo
echo "[Stage C-2] MyModel(pre4_post2) final run"
"${PYTHON_BIN}" "${QI_DIR}/run_quick_experiment.py" \
  --python-bin "${PYTHON_BIN}" \
  --run-root "${RUN_DIR}" \
  --run-name "${STAGE_C_MODEL_NAME}" \
  --max-steps "${TARGET_STEP}" \
  --val-check-interval "${VAL_CHECK_INTERVAL}" \
  --limit-train-batches "${TARGET_STEP}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES}" \
  --limit-test-batches "${LIMIT_TEST_BATCHES}" \
  --window-size 20 \
  --num-bins 10 \
  --print-every 10 \
  --overrides \
    "experiment=hg38/gene_express" \
    "model=genomic_span_tokenizer" \
    "task=gene_pred" \
    "train.single_CV=11" \
    "dataset.expr_type=CAGE" \
    "dataset.cell_type=GM12878" \
    "dataset.data_folder=/data1/ytshi/GeneExp" \
    "dataset.batch_size=${BATCH_SIZE}" \
    "dataset.batch_size_eval=${BATCH_SIZE_EVAL}" \
    "model.post_token_backbone=caduceus" \
    "+model.post_token_backbone_layers=2" \
    "model.pre_token_backbone.config.n_layer=4" \
  "${EXTRA_DRY_ARGS[@]}"

if [[ "${DRY_RUN}" != "1" ]]; then
  echo
  echo "[Stage D] Summarize comparison"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_compare.py" \
    --baseline-metrics "${RUN_DIR}/${STAGE_C_BASE_NAME}/quick_loss_metrics.json" \
    --my-model-metrics "${RUN_DIR}/${STAGE_C_MODEL_NAME}/quick_loss_metrics.json" \
    --decision "${DECISION_JSON}" \
    --output-json "${COMPARE_JSON}" \
    --output-md "${COMPARE_MD}"
else
  echo "[Stage D] dry-run: skip summary generation"
fi

echo
echo "[Done] run_dir=${RUN_DIR}"
if [[ "${DRY_RUN}" != "1" ]]; then
  echo "[Done] decision=${DECISION_JSON}"
  echo "[Done] compare_json=${COMPARE_JSON}"
  echo "[Done] compare_md=${COMPARE_MD}"
fi

