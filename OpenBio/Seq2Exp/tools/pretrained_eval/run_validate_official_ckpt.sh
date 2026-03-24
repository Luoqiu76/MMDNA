#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_JSON="${1:-$REPO_ROOT/outputs/pretrained_eval/GM12878_Seq2Exp_soft_test/config.json}"
CKPT_PATH="${2:-$REPO_ROOT/pretrained/GeneExp_Seq2Exp/GM12878_Seq2Exp_soft.ckpt}"
OUTPUT_DIR="${3:-$REPO_ROOT/outputs/pretrained_eval/GM12878_Seq2Exp_soft_val_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"

exec /home/ytshi/.conda/envs/GeneExp/bin/python -u tools/pretrained_eval/validate_official_ckpt.py \
  --config-json "$CONFIG_JSON" \
  --ckpt "$CKPT_PATH" \
  --output-dir "$OUTPUT_DIR"
