#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/ytshi/.conda/envs/GeneExp/bin/python}"
MAX_WORKERS="${MAX_WORKERS:-2}"
WAIT_SECONDS="${WAIT_SECONDS:-60}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
MEMORY_THRESHOLD_MB="${MEMORY_THRESHOLD_MB:-1024}"
UTIL_THRESHOLD="${UTIL_THRESHOLD:-10}"
RUN_ROOT="${RUN_ROOT:-outputs/quick_iter/prototype_search}"
HISTORICAL_CHAMPION_MSE="${HISTORICAL_CHAMPION_MSE:-0.2953847647}"
BASELINE_METRICS="${BASELINE_METRICS:-outputs/quick_iter/20260320_qi_baseline_bimamba_auxloss/quick_loss_metrics.json}"
# 2/6 是硬禁用；0/1 在当前机器上历史上会卡 CUDA 初始化，这里默认也排除，必要时可手动覆盖。
EXTRA_BAD_GPU_INDICES="${EXTRA_BAD_GPU_INDICES:-0,1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

STAMP="$(date +%Y%m%d_%H%M%S)"
PIPE_SESSION="bestmodel_bs1_iter_${STAMP}"
PIPE_ROOT="${REPO_ROOT}/${RUN_ROOT}/${STAMP}_bestmodel_bs1_iter"
SMOKE_DIR="${PIPE_ROOT}/smoke_bs1"
ANCHOR_DIR="${PIPE_ROOT}/anchor_bs1"
VARIANT_DIR="${PIPE_ROOT}/variants_bs1"

mkdir -p "${PIPE_ROOT}"

PIPE_SCRIPT="${PIPE_ROOT}/pipeline.sh"
cat > "${PIPE_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd ${REPO_ROOT}
export EXTRA_BAD_GPU_INDICES=${EXTRA_BAD_GPU_INDICES}

echo "[BestModelBS1Pipeline] repo=${REPO_ROOT}"
echo "[BestModelBS1Pipeline] extra_bad_gpu_indices=\${EXTRA_BAD_GPU_INDICES}"
echo "[BestModelBS1Pipeline] pipeline_root=${PIPE_ROOT}"

mkdir -p ${SMOKE_DIR}
${PYTHON_BIN} -u tools/quick_iter/prototype_search/run_prototype_search.py \\
  --python-bin ${PYTHON_BIN} \\
  --run-dir ${SMOKE_DIR} \\
  --search-id smoke_bs1_${STAMP} \\
  --controller-session ${PIPE_SESSION} \\
  --max-workers ${MAX_WORKERS} \\
  --gpu-memory-threshold ${MEMORY_THRESHOLD_MB} \\
  --gpu-util-threshold ${UTIL_THRESHOLD} \\
  --gpu-wait-seconds ${WAIT_SECONDS} \\
  --gpu-max-wait-seconds ${MAX_WAIT_SECONDS} \\
  --baseline-metrics ${BASELINE_METRICS} \\
  --historical-champion-mse ${HISTORICAL_CHAMPION_MSE} \\
  --round1-matrix ${REPO_ROOT}/tools/quick_iter/prototype_search/prototype_matrix_bs1_smoke.json \\
  --round2-matrix ${REPO_ROOT}/tools/quick_iter/prototype_search/prototype_matrix_empty.json \\
  --smoke \\
  --smoke-cases 5 \\
  --smoke-steps 3 \\
  2>&1 | tee ${SMOKE_DIR}/controller.log

${PYTHON_BIN} -u - <<'PY'
import json
from pathlib import Path
manifest = json.loads(Path("${SMOKE_DIR}/search_manifest.json").read_text(encoding="utf-8"))
failed = [r.get("run_name") for r in manifest.get("runs", []) if r.get("status") != "ok"]
if failed:
    print("[BestModelBS1Pipeline] smoke failed:", failed, flush=True)
    raise SystemExit(1)
print("[BestModelBS1Pipeline] smoke passed", flush=True)
PY

mkdir -p ${ANCHOR_DIR}
${PYTHON_BIN} -u tools/quick_iter/prototype_search/run_prototype_search.py \\
  --python-bin ${PYTHON_BIN} \\
  --run-dir ${ANCHOR_DIR} \\
  --search-id anchor_bs1_${STAMP} \\
  --controller-session ${PIPE_SESSION} \\
  --max-workers ${MAX_WORKERS} \\
  --gpu-memory-threshold ${MEMORY_THRESHOLD_MB} \\
  --gpu-util-threshold ${UTIL_THRESHOLD} \\
  --gpu-wait-seconds ${WAIT_SECONDS} \\
  --gpu-max-wait-seconds ${MAX_WAIT_SECONDS} \\
  --baseline-metrics ${BASELINE_METRICS} \\
  --strong-target-mse 0 \\
  --historical-champion-mse ${HISTORICAL_CHAMPION_MSE} \\
  --round1-matrix ${REPO_ROOT}/tools/quick_iter/prototype_search/prototype_matrix_bs1_anchor.json \\
  --round2-matrix ${REPO_ROOT}/tools/quick_iter/prototype_search/prototype_matrix_empty.json \\
  2>&1 | tee ${ANCHOR_DIR}/controller.log

${PYTHON_BIN} -u - <<'PY'
import json
from pathlib import Path
manifest = json.loads(Path("${ANCHOR_DIR}/search_manifest.json").read_text(encoding="utf-8"))
ok = [r for r in manifest.get("runs", []) if r.get("status") == "ok" and r.get("test_mse") is not None]
if not ok:
    raise SystemExit("[BestModelBS1Pipeline] anchor run missing valid test/mse")
best = sorted(ok, key=lambda r: (float(r["test_mse"]), float(r.get("val_mse", 1e18))))[0]
payload = {
    "run_name": best.get("run_name"),
    "test_mse": float(best.get("test_mse")),
    "val_mse": float(best.get("val_mse")) if best.get("val_mse") is not None else None,
    "run_dir": best.get("run_dir"),
}
Path("${PIPE_ROOT}/anchor_result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[BestModelBS1Pipeline] anchor test/mse={payload['test_mse']:.9f}", flush=True)
PY

ANCHOR_MSE="\$(${PYTHON_BIN} -u - <<'PY'
import json
from pathlib import Path
print(json.loads(Path('${PIPE_ROOT}/anchor_result.json').read_text(encoding='utf-8'))['test_mse'])
PY
)"
echo "[BestModelBS1Pipeline] anchor_mse=\${ANCHOR_MSE}"

mkdir -p ${VARIANT_DIR}
${PYTHON_BIN} -u tools/quick_iter/prototype_search/run_prototype_search.py \\
  --python-bin ${PYTHON_BIN} \\
  --run-dir ${VARIANT_DIR} \\
  --search-id variants_bs1_${STAMP} \\
  --controller-session ${PIPE_SESSION} \\
  --max-workers ${MAX_WORKERS} \\
  --gpu-memory-threshold ${MEMORY_THRESHOLD_MB} \\
  --gpu-util-threshold ${UTIL_THRESHOLD} \\
  --gpu-wait-seconds ${WAIT_SECONDS} \\
  --gpu-max-wait-seconds ${MAX_WAIT_SECONDS} \\
  --baseline-metrics ${BASELINE_METRICS} \\
  --strong-target-mse 0 \\
  --current-best-proto-mse "\${ANCHOR_MSE}" \\
  --anchor-test-mse "\${ANCHOR_MSE}" \\
  --historical-champion-mse ${HISTORICAL_CHAMPION_MSE} \\
  --round1-matrix ${REPO_ROOT}/tools/quick_iter/prototype_search/prototype_matrix_empty.json \\
  --round2-matrix ${REPO_ROOT}/tools/quick_iter/prototype_search/prototype_matrix_bs1_variants.json \\
  2>&1 | tee ${VARIANT_DIR}/controller.log

echo "[BestModelBS1Pipeline] done"
echo "[BestModelBS1Pipeline] smoke_dir=${SMOKE_DIR}"
echo "[BestModelBS1Pipeline] anchor_dir=${ANCHOR_DIR}"
echo "[BestModelBS1Pipeline] variant_dir=${VARIANT_DIR}"
EOF
chmod +x "${PIPE_SCRIPT}"

tmux new-session -d -s "${PIPE_SESSION}" -c "${REPO_ROOT}" "bash ${PIPE_SCRIPT}"

echo "[BestModelBS1Pipeline]"
echo "  session=${PIPE_SESSION}"
echo "  pipeline_root=${PIPE_ROOT}"
echo "  smoke_dir=${SMOKE_DIR}"
echo "  anchor_dir=${ANCHOR_DIR}"
echo "  variant_dir=${VARIANT_DIR}"
echo ""
echo "Attach:"
echo "  tmux attach -t ${PIPE_SESSION}"
