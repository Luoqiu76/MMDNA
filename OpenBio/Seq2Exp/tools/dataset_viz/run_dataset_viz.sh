#!/usr/bin/env bash
set -euo pipefail

# 零参数运行；常用配置直接改这里。

PYTHON_BIN="python"
CONFIG_DIR="configs"
CONFIG_NAME="config"

# 常用 override：只要保证能解析出 dataset / loader 即可
OVERRIDES=(
  "experiment=hg38/gene_express"
  "model=gene_express_bi_mamba"
)

SPLIT="train"      # train / val / test
BATCHES=2          # 打印前几个 batch 结构
SAMPLE_INDEX=0     # 展示哪条样本
SAMPLE_DEPTH=5     # 单样本字段递归深度
DNA_WINDOW=48      # DNA 前中后窗口长度
LOADER_BATCH_SIZE=0  # >0 覆盖 loader.batch_size

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

echo "[Info] repo=${REPO_ROOT}"
echo "[Info] python=${PYTHON_BIN}"
echo "[Info] overrides=${OVERRIDES[*]}"
echo "[Info] split=${SPLIT} batches=${BATCHES} sample_index=${SAMPLE_INDEX}"

"${PYTHON_BIN}" tools/dataset_viz/inspect_dataset.py \
  --config-dir "${CONFIG_DIR}" \
  --config-name "${CONFIG_NAME}" \
  --overrides "${OVERRIDES[@]}" \
  --split "${SPLIT}" \
  --batches "${BATCHES}" \
  --sample-index "${SAMPLE_INDEX}" \
  --sample-depth "${SAMPLE_DEPTH}" \
  --dna-window "${DNA_WINDOW}" \
  --loader-batch-size "${LOADER_BATCH_SIZE}"
