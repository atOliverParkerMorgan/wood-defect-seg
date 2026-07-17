#!/bin/bash
# One-command bootstrap for wood-defect-seg (Bash/Linux/macOS).
#   ./setup.sh              install + register trainer + unit tests + full smoke test
#   ./setup.sh --skip-smoke skip the (slower) end-to-end nnU-Net smoke test

set -e

skip_smoke=false
while [[ $# -gt 0 ]]; do
  case $1 in
    --skip-smoke) skip_smoke=true; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

cd "$(dirname "$0")"

echo -e "\033[36m== wood-defect-seg setup ==\033[0m"

echo -e "\033[36m\n[1/4] Installing dependencies (poetry install)...\033[0m"
poetry install

echo -e "\033[36m\n[2/4] Registering nnUNetTrainerWoodDefect into nnU-Net...\033[0m"
poetry run wood-seg register-trainer

echo -e "\033[36m\n[3/4] Running fast unit tests...\033[0m"
poetry run pytest -q -m "not slow"

if [ "$skip_smoke" = true ]; then
    echo -e "\033[33m\n[4/4] Skipping end-to-end smoke test (--skip-smoke).\033[0m"
else
    echo -e "\033[36m\n[4/4] Running end-to-end smoke test (synthetic data, CPU, ~a few minutes)...\033[0m"
    poetry run wood-seg smoke-test
fi

echo -e "\033[32m\nSetup complete.\033[0m"
echo "Next: put data in data/raw/{images,labels}, then 'poetry run wood-seg prepare ...'."
