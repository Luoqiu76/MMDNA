#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${1:-GeneExp}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH" >&2
  exit 1
fi

echo "[1/5] Creating conda env from explicit lockfile: ${ENV_NAME}"
conda create -y -n "${ENV_NAME}" --file "${SCRIPT_DIR}/GeneExp.conda.explicit.txt"

echo "[2/5] Installing pip packages freeze into ${ENV_NAME}"
conda run -n "${ENV_NAME}" python -m pip install -r "${SCRIPT_DIR}/GeneExp.pip.freeze.txt"

echo "[3/5] Verifying key runtime versions"
conda run -n "${ENV_NAME}" python - <<'PY'
import sys
import torch
print("python", sys.version)
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_runtime", torch.version.cuda)
PY

echo "[4/5] Exporting recreated environment snapshots"
conda env export -n "${ENV_NAME}" > "${SCRIPT_DIR}/${ENV_NAME}.recreated.full.yml"
conda list -n "${ENV_NAME}" --explicit > "${SCRIPT_DIR}/${ENV_NAME}.recreated.explicit.txt"

echo "[5/5] Done"
echo "Environment '${ENV_NAME}' recreated."
echo "Activate with: conda activate ${ENV_NAME}"
