#!/bin/bash
# One-command bootstrap for wood-defect-seg (Linux / macOS).
#   ./setup.sh               install + register trainer + unit tests + full smoke test
#   ./setup.sh --skip-smoke  skip the (slower) end-to-end nnU-Net smoke test
set -euo pipefail
cd "$(dirname "$0")"

SKIP_SMOKE=0
[[ "${1:-}" == "--skip-smoke" ]] && SKIP_SMOKE=1

echo "== wood-defect-seg setup =="

echo -e "\n[1/4] Installing dependencies (poetry install)..."
poetry install

echo -e "\n[2/4] Registering nnUNetTrainerWoodDefect into nnU-Net..."
poetry run wood-seg register-trainer

echo -e "\n[3/4] Running fast unit tests..."
poetry run pytest -q -m "not slow"

if [[ "$SKIP_SMOKE" == "1" ]]; then
    echo -e "\n[4/4] Skipping end-to-end smoke test (--skip-smoke)."
else
    echo -e "\n[4/4] Running end-to-end smoke test (synthetic data, CPU, ~a few minutes)..."
    poetry run wood-seg smoke-test
fi

echo -e "\nSetup complete."
echo "Next: put data in data/raw/{images,labels}, then 'poetry run wood-seg prepare ...'."
