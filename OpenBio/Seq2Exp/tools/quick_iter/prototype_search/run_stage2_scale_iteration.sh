#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/ytshi/.conda/envs/GeneExp/bin/python}"
MAX_WORKERS="${MAX_WORKERS:-2}"
WAIT_SECONDS="${WAIT_SECONDS:-60}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
MEMORY_THRESHOLD_MB="${MEMORY_THRESHOLD_MB:-1024}"
UTIL_THRESHOLD="${UTIL_THRESHOLD:-10}"
RUN_ROOT="${RUN_ROOT:-outputs/quick_iter/prototype_search}"
# 当前节点上 0/1 会卡在 CUDA 初始化，2/6 是已知坏卡。
EXTRA_BAD_GPU_INDICES="${EXTRA_BAD_GPU_INDICES:-0,1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

STAMP="$(date +%Y%m%d_%H%M%S)"
PIPE_SESSION="mmstage2_scale_${STAMP}"
PIPE_LOG_ROOT="${REPO_ROOT}/${RUN_ROOT}/stage2_pipeline_${STAMP}"
SMOKE_SEARCH_ID="stage2_smoke_${STAMP}"
FULL_SEARCH_ID="stage2_search_${STAMP}"
SMOKE_RUN_DIR="${PIPE_LOG_ROOT}/${SMOKE_SEARCH_ID}"
FULL_RUN_DIR="${PIPE_LOG_ROOT}/${FULL_SEARCH_ID}"

mkdir -p "${PIPE_LOG_ROOT}"

PIPE_SCRIPT="${PIPE_LOG_ROOT}/pipeline.sh"
cat > "${PIPE_SCRIPT}" <<EOF
set -euo pipefail
cd ${REPO_ROOT}
export EXTRA_BAD_GPU_INDICES=${EXTRA_BAD_GPU_INDICES}

echo "[Stage2Pipeline] repo=${REPO_ROOT}"
echo "[Stage2Pipeline] extra_bad_gpu_indices=\${EXTRA_BAD_GPU_INDICES}"
echo "[Stage2Pipeline] smoke_run_dir=${SMOKE_RUN_DIR}"
echo "[Stage2Pipeline] full_run_dir=${FULL_RUN_DIR}"

mkdir -p ${SMOKE_RUN_DIR}
${PYTHON_BIN} -u tools/quick_iter/prototype_search/run_prototype_search.py \\
  --python-bin ${PYTHON_BIN} \\
  --run-dir ${SMOKE_RUN_DIR} \\
  --search-id ${SMOKE_SEARCH_ID} \\
  --controller-session ${PIPE_SESSION} \\
  --max-workers ${MAX_WORKERS} \\
  --gpu-memory-threshold ${MEMORY_THRESHOLD_MB} \\
  --gpu-util-threshold ${UTIL_THRESHOLD} \\
  --gpu-wait-seconds ${WAIT_SECONDS} \\
  --gpu-max-wait-seconds ${MAX_WAIT_SECONDS} \\
  --smoke \\
  --smoke-cases 4 \\
  --smoke-steps 3 \\
  --round1-matrix ${REPO_ROOT}/tools/quick_iter/prototype_search/prototype_matrix_round2.json \\
  2>&1 | tee ${SMOKE_RUN_DIR}/controller.log

${PYTHON_BIN} -u - <<'PY'
import json
from pathlib import Path
manifest = json.loads(Path("${SMOKE_RUN_DIR}/search_manifest.json").read_text(encoding="utf-8"))
runs = manifest.get("runs", [])
failed = [r for r in runs if r.get("status") != "ok"]
if failed:
    print("[Stage2Pipeline] smoke failed:", [r.get("run_name") for r in failed], flush=True)
    raise SystemExit(1)
print("[Stage2Pipeline] smoke passed", flush=True)
PY

mkdir -p ${FULL_RUN_DIR}
${PYTHON_BIN} -u tools/quick_iter/prototype_search/run_prototype_search.py \\
  --python-bin ${PYTHON_BIN} \\
  --run-dir ${FULL_RUN_DIR} \\
  --search-id ${FULL_SEARCH_ID} \\
  --controller-session ${PIPE_SESSION} \\
  --max-workers ${MAX_WORKERS} \\
  --gpu-memory-threshold ${MEMORY_THRESHOLD_MB} \\
  --gpu-util-threshold ${UTIL_THRESHOLD} \\
  --gpu-wait-seconds ${WAIT_SECONDS} \\
  --gpu-max-wait-seconds ${MAX_WAIT_SECONDS} \\
  2>&1 | tee ${FULL_RUN_DIR}/controller.log
EOF
chmod +x "${PIPE_SCRIPT}"

tmux new-session -d -s "${PIPE_SESSION}" -c "${REPO_ROOT}" "bash ${PIPE_SCRIPT}"

echo "[Stage2Pipeline]"
echo "  session=${PIPE_SESSION}"
echo "  pipeline_root=${PIPE_LOG_ROOT}"
echo "  smoke_run_dir=${SMOKE_RUN_DIR}"
echo "  full_run_dir=${FULL_RUN_DIR}"
echo ""
echo "Attach:"
echo "  tmux attach -t ${PIPE_SESSION}"
