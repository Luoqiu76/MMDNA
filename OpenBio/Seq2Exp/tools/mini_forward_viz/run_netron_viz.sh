#!/usr/bin/env bash
# 历史文件名保留（run_netron_viz.sh），当前功能已改为 tiny-train 收敛性测试。
#
# 你只需要直接运行：
#   bash tools/mini_forward_viz/run_netron_viz.sh
#
# 所有参数都在下面“配置区”改，不需要命令行传参。

# -------------------------- 配置区（按需修改） --------------------------
MODEL_CFG="configs/model/genomic_span_tokenizer.yaml"
# MODEL_CFG="configs/model/gene_express_bi_mamba.yaml"
# MODEL_CFG="configs/model/gene_express_hyena.yaml"
# MODEL_CFG="configs/model/gene_express_mamba.yaml"
SAMPLES=32
STEPS=300
REPEATS=3
SEQ_LEN=128
BATCH_SIZE=8

LR=1e-3
WEIGHT_DECAY=1e-2
GRAD_CLIP=1.0
SEED=2026
LOG_INTERVAL=20

# 设备配置：
# - DEVICE 建议用 cuda
# - GPU_IDS 是 CUDA_VISIBLE_DEVICES 的值，例如 "0"、"1"、"0,1"
DEVICE="cuda"
GPU_IDS="0"

# Python 可执行文件（默认当前环境 python）
PYTHON_BIN="python"
# ----------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

if [[ "${DEVICE}" == "cuda" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
fi

echo "[Info] Repo: ${REPO_ROOT}"
echo "[Info] Python: ${PYTHON_BIN}"
echo "[Info] Model cfg: ${MODEL_CFG}"
echo "[Info] Device: ${DEVICE}"
if [[ "${DEVICE}" == "cuda" ]]; then
  echo "[Info] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
fi
echo "[Info] samples=${SAMPLES} steps=${STEPS} repeats=${REPEATS}"
echo "[Info] seq_len=${SEQ_LEN} batch_size=${BATCH_SIZE}"
echo "[Info] lr=${LR} weight_decay=${WEIGHT_DECAY} grad_clip=${GRAD_CLIP}"

"${PYTHON_BIN}" - <<'PY'
import importlib.util
import sys
if importlib.util.find_spec("torch") is None:
    print("[Error] 当前 python 环境没有 torch。请先激活 GeneExp 环境再运行。", file=sys.stderr)
    print("        示例: conda activate GeneExp", file=sys.stderr)
    sys.exit(1)
PY

"${PYTHON_BIN}" tools/mini_forward_viz/run_small_forward.py \
  --model-cfg "${MODEL_CFG}" \
  --samples "${SAMPLES}" \
  --steps "${STEPS}" \
  --repeats "${REPEATS}" \
  --batch-size "${BATCH_SIZE}" \
  --seq-len "${SEQ_LEN}" \
  --device "${DEVICE}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --grad-clip "${GRAD_CLIP}" \
  --seed "${SEED}" \
  --log-interval "${LOG_INTERVAL}"

echo "[Done] tiny-train 完成。"
