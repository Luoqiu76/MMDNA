#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DEFAULT_PYTHON_BIN="/home/ytshi/.conda/envs/GeneExp/bin/python"
if [ -x "${DEFAULT_PYTHON_BIN}" ]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON_BIN}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi
TS="$(date +%Y%m%d_%H%M%S)"
SEARCH_ID="mmtok0323_${TS}"
RUN_ROOT="${REPO_ROOT}/outputs/quick_iter/mm_tokenize_0323/${SEARCH_ID}"
SESSION_NAME="mmtok0323_${TS}"

mkdir -p "${RUN_ROOT}"

cat > "${RUN_ROOT}/pipeline.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="__REPO_ROOT__"
PYTHON_BIN="__PYTHON_BIN__"
RUN_ROOT="__RUN_ROOT__"
SEARCH_ID="__SEARCH_ID__"
SESSION_NAME="__SESSION_NAME__"

echo "[MMTokenize0323Pipeline] repo=${REPO_ROOT}"
echo "[MMTokenize0323Pipeline] run_root=${RUN_ROOT}"

export EXTRA_BAD_GPU_INDICES="${EXTRA_BAD_GPU_INDICES:-0,1}"

SMOKE_DIR="${RUN_ROOT}/stage0_smoke"
ANCHOR_DIR="${RUN_ROOT}/stage1_anchor"
BASE_DIR="${RUN_ROOT}/stage2_base15"
STAGE2_DIR="${RUN_ROOT}/stage3_refine_top3"
STAGE3_DIR="${RUN_ROOT}/stage4_stability_top1"

"${PYTHON_BIN}" tools/quick_iter/mm_tokenize_0323/run_mm_tokenize_0323_search.py \
  --python-bin "${PYTHON_BIN}" \
  --run-dir "${SMOKE_DIR}" \
  --search-id "${SEARCH_ID}_smoke" \
  --controller-session "${SESSION_NAME}" \
  --matrix "${REPO_ROOT}/tools/quick_iter/mm_tokenize_0323/matrix_smoke.json" \
  --mode smoke

python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("__RUN_ROOT__/stage0_smoke/search_manifest.json").read_text(encoding="utf-8"))
failed = [r for r in manifest["runs"] if r.get("status") != "ok"]
if failed:
    print("[MMTokenize0323Pipeline] smoke failed:")
    for rec in failed:
        print(" -", rec["run_name"], rec.get("status"))
    raise SystemExit(1)
print("[MMTokenize0323Pipeline] smoke passed")
PY

"${PYTHON_BIN}" tools/quick_iter/mm_tokenize_0323/run_mm_tokenize_0323_search.py \
  --python-bin "${PYTHON_BIN}" \
  --run-dir "${ANCHOR_DIR}" \
  --search-id "${SEARCH_ID}_anchor" \
  --controller-session "${SESSION_NAME}" \
  --matrix "${REPO_ROOT}/tools/quick_iter/mm_tokenize_0323/matrix_anchor.json" \
  --mode full

python - <<'PY'
import json
from pathlib import Path
anchor_manifest = Path("__RUN_ROOT__/stage1_anchor/search_manifest.json")
anchor = json.loads(anchor_manifest.read_text(encoding="utf-8"))["runs"][0]
print("[Anchor]", anchor["run_name"], anchor.get("test_mse"), anchor.get("test_mae"), anchor.get("test_pearson"))
PY

"${PYTHON_BIN}" tools/quick_iter/mm_tokenize_0323/run_mm_tokenize_0323_search.py \
  --python-bin "${PYTHON_BIN}" \
  --run-dir "${BASE_DIR}" \
  --search-id "${SEARCH_ID}_base15" \
  --controller-session "${SESSION_NAME}" \
  --matrix "${REPO_ROOT}/tools/quick_iter/mm_tokenize_0323/matrix_base15.json" \
  --mode full

python - <<'PY'
import json
from pathlib import Path

CURRENT_BEST = {"mse": 0.2756849229, "mae": 0.4347685874, "pearson": 0.7466719747}

manifest = json.loads(Path("__RUN_ROOT__/stage2_base15/search_manifest.json").read_text(encoding="utf-8"))
runs = [r for r in manifest["runs"] if r.get("status") == "ok"]

def beats(rec):
    return (
        rec.get("test_mse") is not None and rec.get("test_mae") is not None and rec.get("test_pearson") is not None
        and float(rec["test_mse"]) < CURRENT_BEST["mse"]
        and float(rec["test_mae"]) < CURRENT_BEST["mae"]
        and float(rec["test_pearson"]) > CURRENT_BEST["pearson"]
    )

def key(rec):
    return (
        0 if beats(rec) else 1,
        -float(rec.get("test_pearson", float("-inf"))),
        float(rec.get("test_mse", float("inf"))),
        float(rec.get("test_mae", float("inf"))),
    )

runs.sort(key=key)
if runs and beats(runs[0]):
    print("[Stage2] early stop: best run already beats current best on all three metrics")
    Path("__RUN_ROOT__/EARLY_STOP_STAGE2.txt").write_text(runs[0]["run_name"], encoding="utf-8")
    raise SystemExit(0)

top3 = runs[:3]
out = []
family_map = {
    "SignalConditionedCosineBoundaryChunkerModel": [["model.center_keep_len=1000"], ["model.center_keep_len=4000"], ["optimizer.lr=3e-4"]],
    "SignalGatedMoEBoundaryRouterModel": [["model.center_keep_len=1000"], ["model.center_keep_len=4000"], ["optimizer.lr=3e-4"]],
    "PromoterCenterProtectedDifferentiableSegmenterModel": [["model.center_keep_len=1000"], ["model.center_keep_len=4000"], ["optimizer.lr=3e-4"]],
    "CrossAttnSignalBoundaryPredictorModel": [["model.center_keep_len=1000"], ["model.center_keep_len=4000"], ["optimizer.lr=3e-4"]],
    "HierarchicalMultiResSignalChunkerModel": [["model.center_keep_len=1000"], ["model.center_keep_len=4000"], ["optimizer.lr=3e-4"]],
    "VariateAwareSignalTokenizerModel": [["model.center_keep_len=1000"], ["model.center_keep_len=4000"], ["optimizer.lr=3e-4"]],
    "GatedConvBoundaryNetModel": [["model.center_keep_len=1000"], ["model.center_keep_len=4000"], ["optimizer.lr=3e-4"]],
    "MambaBoundaryPredictorModel": [["model.center_keep_len=1000"], ["model.center_keep_len=4000"], ["optimizer.lr=3e-4"]],
    "MultiModalToMeSoftMergerModel": [["model.merge_ratio=0.35"], ["model.merge_ratio=0.65"], ["optimizer.lr=3e-4"]],
    "DistalPruningSoftMergerModel": [["model.merge_ratio=0.35"], ["model.merge_ratio=0.65"], ["optimizer.lr=3e-4"]],
    "MotifConditionedSignalMergerModel": [["model.merge_ratio=0.35"], ["model.merge_ratio=0.65"], ["optimizer.lr=3e-4"]],
    "BudgetedSignalTokenAllocatorModel": [["model.token_budget=48"], ["model.token_budget=24"], ["optimizer.lr=3e-4"]],
    "PeakAwareAdaptiveMaskSegmentationModel": [["model.signal_recon_weight=0.05","model.segmentation_weight=0.05","model.merge_recon_weight=0.025"], ["model.signal_recon_weight=0.2","model.segmentation_weight=0.2","model.merge_recon_weight=0.1"], ["optimizer.lr=3e-4"]],
    "SoftSegmentationHeadWithSignalReconstructionModel": [["model.signal_recon_weight=0.05","model.segmentation_weight=0.05","model.merge_recon_weight=0.025"], ["model.signal_recon_weight=0.2","model.segmentation_weight=0.2","model.merge_recon_weight=0.1"], ["optimizer.lr=3e-4"]],
    "EndToEndJointTrainingSegmenterModel": [["model.signal_recon_weight=0.05","model.segmentation_weight=0.05","model.merge_recon_weight=0.025"], ["model.signal_recon_weight=0.2","model.segmentation_weight=0.2","model.merge_recon_weight=0.1"], ["optimizer.lr=3e-4"]],
}

for rec in top3:
    extra = family_map.get(rec["model_name"], [["optimizer.lr=3e-4"], ["model.center_keep_len=1000"], ["model.center_keep_len=4000"]])
    variant_names = ["refine_a", "refine_b", "refine_c"]
    for name, over in zip(variant_names, extra):
        out.append({
            "case_name": rec["case_name"],
            "model_name": rec["model_name"],
            "group": rec.get("group", "unknown"),
            "overrides": list(rec.get("overrides", [])) + over + [f"model.dropout=0.1"],
            "variant_name": name,
        })

Path("__RUN_ROOT__/stage3_refine_matrix.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[Stage2] generated {len(out)} refinement jobs")
PY

if [ ! -f "${RUN_ROOT}/EARLY_STOP_STAGE2.txt" ]; then
  "${PYTHON_BIN}" tools/quick_iter/mm_tokenize_0323/run_mm_tokenize_0323_search.py \
    --python-bin "${PYTHON_BIN}" \
    --run-dir "${STAGE2_DIR}" \
    --search-id "${SEARCH_ID}_refine_top3" \
    --controller-session "${SESSION_NAME}" \
    --matrix "${RUN_ROOT}/stage3_refine_matrix.json" \
    --mode full

  python - <<'PY'
import json
from pathlib import Path
CURRENT_BEST = {"mse": 0.2756849229, "mae": 0.4347685874, "pearson": 0.7466719747}
manifest = json.loads(Path("__RUN_ROOT__/stage3_refine_top3/search_manifest.json").read_text(encoding="utf-8"))
runs = [r for r in manifest["runs"] if r.get("status") == "ok"]
def beats(rec):
    return rec.get("test_mse") is not None and rec.get("test_mae") is not None and rec.get("test_pearson") is not None and float(rec["test_mse"]) < CURRENT_BEST["mse"] and float(rec["test_mae"]) < CURRENT_BEST["mae"] and float(rec["test_pearson"]) > CURRENT_BEST["pearson"]
def key(rec):
    return (0 if beats(rec) else 1, -float(rec.get("test_pearson", float("-inf"))), float(rec.get("test_mse", float("inf"))), float(rec.get("test_mae", float("inf"))))
runs.sort(key=key)
if runs and beats(runs[0]):
    Path("__RUN_ROOT__/EARLY_STOP_STAGE3.txt").write_text(runs[0]["run_name"], encoding="utf-8")
    raise SystemExit(0)
best = runs[0]
stage4 = [
    {"case_name": best["case_name"], "model_name": best["model_name"], "group": best.get("group","unknown"), "overrides": list(best.get("overrides", [])) + ["optimizer.lr=8e-4"], "variant_name": "lr8e4"},
    {"case_name": best["case_name"], "model_name": best["model_name"], "group": best.get("group","unknown"), "overrides": list(best.get("overrides", [])) + ["model.dropout=0.0"], "variant_name": "drop0"},
]
Path("__RUN_ROOT__/stage4_stability_matrix.json").write_text(json.dumps(stage4, ensure_ascii=False, indent=2), encoding="utf-8")
PY
fi

if [ ! -f "${RUN_ROOT}/EARLY_STOP_STAGE2.txt" ] && [ ! -f "${RUN_ROOT}/EARLY_STOP_STAGE3.txt" ]; then
  "${PYTHON_BIN}" tools/quick_iter/mm_tokenize_0323/run_mm_tokenize_0323_search.py \
    --python-bin "${PYTHON_BIN}" \
    --run-dir "${STAGE3_DIR}" \
    --search-id "${SEARCH_ID}_stability" \
    --controller-session "${SESSION_NAME}" \
    --matrix "${RUN_ROOT}/stage4_stability_matrix.json" \
    --mode full
fi
EOF

sed -i "s|__REPO_ROOT__|${REPO_ROOT}|g" "${RUN_ROOT}/pipeline.sh"
sed -i "s|__PYTHON_BIN__|${PYTHON_BIN}|g" "${RUN_ROOT}/pipeline.sh"
sed -i "s|__RUN_ROOT__|${RUN_ROOT}|g" "${RUN_ROOT}/pipeline.sh"
sed -i "s|__SEARCH_ID__|${SEARCH_ID}|g" "${RUN_ROOT}/pipeline.sh"
sed -i "s|__SESSION_NAME__|${SESSION_NAME}|g" "${RUN_ROOT}/pipeline.sh"
chmod +x "${RUN_ROOT}/pipeline.sh"

tmux new-session -d -s "${SESSION_NAME}" -c "${REPO_ROOT}"
tmux send-keys -t "${SESSION_NAME}" "bash ${RUN_ROOT}/pipeline.sh" C-m

echo "[MMTokenize0323] session=${SESSION_NAME}"
echo "[MMTokenize0323] attach=tmux attach -t ${SESSION_NAME}"
echo "[MMTokenize0323] run_root=${RUN_ROOT}"
