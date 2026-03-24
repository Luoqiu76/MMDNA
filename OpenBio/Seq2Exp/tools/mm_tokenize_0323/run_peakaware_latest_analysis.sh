#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

exec /home/ytshi/.conda/envs/GeneExp/bin/python -u tools/mm_tokenize_0323/analyze_peakaware_latest.py "$@"
