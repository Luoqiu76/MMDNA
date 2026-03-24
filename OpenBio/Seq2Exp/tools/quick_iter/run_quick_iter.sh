#!/usr/bin/env bash
set -euo pipefail

# 零参数快速迭代实验入口。
# 你只改下面配置区，然后直接运行本脚本。

PYTHON_BIN="python"
GPU_IDS="7"

# 基础实验配置（和 Seq2Exp.sh 一样走 train.py + Hydra overrides）
# OVERRIDES=(
#   "experiment=hg38/gene_express"
#   "model=genomic_span_tokenizer"
#   "task=gene_pred"   # 对应 task._name_=gene_expression
#   "train.single_CV=11"
#   "dataset.expr_type=CAGE"
#   "dataset.cell_type=GM12878"
#   "dataset.data_folder=/data1/ytshi/GeneExp"
#   "dataset.batch_size=1"
#   "dataset.batch_size_eval=1"

#   # 规避你当前模型里 post_token_backbone 的 dict/.lower 报错
#   "model.post_token_backbone=caduceus"
#   "+model.post_token_backbone_layers=4"

#   # 你的模型可调参数（按需改）
#   "model.num_latent_tokens=32"
#   "model.cross_attention_layers=1"
#   "model.self_attention_layers=1"
#   "model.span_sizes=[8,16,32,64]"
#   "model.stride_ratio=0.5"
#   "optimizer.lr=5e-4"
# )

OVERRIDES=(
  "experiment=hg38/gene_express"
  "model=gene_express_bimamba_MI_RNP"
  "task=extract_rationale"
  "train.single_CV=11"
  "dataset.expr_type=CAGE"
  "dataset.cell_type=GM12878"
  "dataset.data_folder=/data1/ytshi/GeneExp"
  "dataset.batch_size=1"
  "task.loss.kl_loss_weight=0.01"
  "model.config.prior_scale_factor=10.0"
  "model.config.marginal_mean=0.1"
  "model.config.beta_min=1"
)


# quick 训练控制
RATIO="0.01"           # 相对原 max_steps 的比例（1%）
MIN_STEPS="200"          # 最低 step
MAX_STEPS="200"          # >0 则直接指定 quick max_steps（这里先设成几步用于快速试跑）
VAL_CHECK_INTERVAL="10" # quick 模式建议用整数 step 触发验证
LIMIT_VAL_BATCHES="0.1" 
LIMIT_TEST_BATCHES="0.1"

# loss 趋势统计控制
WINDOW_SIZE="20"
NUM_BINS="10"
PRINT_EVERY="10"

# 输出目录
RUN_ROOT="outputs/quick_iter"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

echo "[Info] repo=${REPO_ROOT}"
echo "[Info] python=${PYTHON_BIN}"
echo "[Info] cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
echo "[Info] overrides=${OVERRIDES[*]}"

"${PYTHON_BIN}" tools/quick_iter/run_quick_experiment.py \
  --python-bin "${PYTHON_BIN}" \
  --overrides "${OVERRIDES[@]}" \
  --ratio "${RATIO}" \
  --min-steps "${MIN_STEPS}" \
  --max-steps "${MAX_STEPS}" \
  --val-check-interval "${VAL_CHECK_INTERVAL}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES}" \
  --limit-test-batches "${LIMIT_TEST_BATCHES}" \
  --window-size "${WINDOW_SIZE}" \
  --num-bins "${NUM_BINS}" \
  --print-every "${PRINT_EVERY}" \
  --run-root "${RUN_ROOT}"
