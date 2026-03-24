#!/usr/bin/env bash
set -euo pipefail

cd /data1/ytshi/AIRS/OpenBio/Seq2Exp

STAMP="$(date +%Y%m%d_%H%M%S)"
SESSION="watch_three_longruns_${STAMP}"
OUT_DIR="/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/monitoring/three_longruns_${STAMP}"
LOG_FILE="${OUT_DIR}/watch.log"

mkdir -p "${OUT_DIR}"

tmux new-session -d -s "${SESSION}" \
  "/home/ytshi/.conda/envs/GeneExp/bin/python -u /data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/monitoring/watch_three_longruns.py 2>&1 | tee ${LOG_FILE}"

echo "session=${SESSION}"
echo "attach=tmux attach -t ${SESSION}"
echo "log=${LOG_FILE}"
