#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
MAX_WORKERS="2"
RUN_ROOT="${RUN_ROOT:-outputs/quick_iter/prototype_search}"
WAIT_SECONDS="${WAIT_SECONDS:-60}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-1800}"
MEMORY_THRESHOLD_MB="${MEMORY_THRESHOLD_MB:-1024}"
UTIL_THRESHOLD="${UTIL_THRESHOLD:-10}"
STRONG_TARGET_MSE="${STRONG_TARGET_MSE:-0.292}"
CURRENT_BEST_PROTO_MSE="${CURRENT_BEST_PROTO_MSE:-0.2953847647}"
PLAIN_CADUCEUS_L6_MSE="${PLAIN_CADUCEUS_L6_MSE:-0.3239744604}"

DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"
SMOKE_CASES="${SMOKE_CASES:-2}"
SMOKE_STEPS="${SMOKE_STEPS:-3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

STAMP="$(date +%Y%m%d_%H%M%S)"
SEARCH_ID="mmproto_${STAMP}"
RUN_DIR="${REPO_ROOT}/${RUN_ROOT}/${SEARCH_ID}"
CTRL_SESSION="mmsearch_ctrl_${STAMP}"
mkdir -p "${RUN_DIR}"

CTRL_CMD=(
  "${PYTHON_BIN}"
  "-u"
  "tools/quick_iter/prototype_search/run_prototype_search.py"
  "--python-bin" "${PYTHON_BIN}"
  "--run-dir" "${RUN_DIR}"
  "--search-id" "${SEARCH_ID}"
  "--controller-session" "${CTRL_SESSION}"
  "--max-workers" "${MAX_WORKERS}"
  "--gpu-memory-threshold" "${MEMORY_THRESHOLD_MB}"
  "--gpu-util-threshold" "${UTIL_THRESHOLD}"
  "--gpu-wait-seconds" "${WAIT_SECONDS}"
  "--gpu-max-wait-seconds" "${MAX_WAIT_SECONDS}"
  "--strong-target-mse" "${STRONG_TARGET_MSE}"
  "--current-best-proto-mse" "${CURRENT_BEST_PROTO_MSE}"
  "--plain-caduceus-l6-mse" "${PLAIN_CADUCEUS_L6_MSE}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
  CTRL_CMD+=("--dry-run")
fi
if [[ "${SMOKE}" == "1" ]]; then
  CTRL_CMD+=("--smoke" "--smoke-cases" "${SMOKE_CASES}" "--smoke-steps" "${SMOKE_STEPS}")
fi

printf -v CTRL_CMD_STR '%q ' "${CTRL_CMD[@]}"
tmux new-session -d -s "${CTRL_SESSION}" -c "${REPO_ROOT}" \
  "bash -lc 'set -euo pipefail; ${CTRL_CMD_STR}2>&1 | tee ${RUN_DIR}/controller.log'"

echo "[PrototypeSearch]"
echo "  repo=${REPO_ROOT}"
echo "  run_dir=${RUN_DIR}"
echo "  controller_session=${CTRL_SESSION}"
echo "  controller_log=${RUN_DIR}/controller.log"
echo "  manifest=${RUN_DIR}/search_manifest.json"
echo ""
echo "Attach:"
echo "  tmux attach -t ${CTRL_SESSION}"
