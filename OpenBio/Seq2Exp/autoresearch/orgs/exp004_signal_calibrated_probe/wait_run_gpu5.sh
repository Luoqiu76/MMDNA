#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/data1/ytshi/AIRS/OpenBio/Seq2Exp/autoresearch/orgs/exp004_signal_calibrated_probe"
WAIT_LOG="${ROOT_DIR}/wait_run_gpu5_20260331.log"
RUN_LOG="${ROOT_DIR}/run_20260331_0548.log"
PYTHON_BIN="/home/ytshi/.conda/envs/GeneExp/bin/python"

echo "[$(date -u +'%F %T')] 等待 GPU 5 释放，准备启动 calibrated signal probe" >> "${WAIT_LOG}"

while true; do
  mem=$(nvidia-smi --id=5 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  util=$(nvidia-smi --id=5 --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' %')
  procs=$(nvidia-smi --id=5 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d;/No running processes found/d')
  if [ -z "${procs}" ] && [ "${mem}" -lt 50 ] && [ "${util}" -lt 10 ]; then
    echo "[$(date -u +'%F %T')] GPU 5 空闲，启动实验" >> "${WAIT_LOG}"
    cd "${ROOT_DIR}"
    CUDA_VISIBLE_DEVICES=5 "${PYTHON_BIN}" train.py > "${RUN_LOG}" 2>&1
    exit $?
  fi
  echo "[$(date -u +'%F %T')] GPU 5 仍忙：mem=${mem}MiB util=${util}% procs=${procs:-none}，30s 后重试" >> "${WAIT_LOG}"
  sleep 30
done
