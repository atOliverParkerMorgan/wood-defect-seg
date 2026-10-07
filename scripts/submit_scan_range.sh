#!/bin/bash
# CPU Slurm ARRAY job: for each unannotated log, find the fully scanned slices, mark the partially
# scanned ends as label 7 ("ignore"), write a QA image and rebuild that log's final labels
# (with its agent and human decisions). One log per array task.
#
# Usage (from repo root):
#   sbatch --array=0-30%6 scripts/submit_scan_range.sh
#   then: poetry run wood-seg annotate scan-range-report      # one page with every cut
#SBATCH --job-name=wood-scan-range
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs
export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg

poetry run wood-seg annotate scan-range --index "$SLURM_ARRAY_TASK_ID" \
    --t "${T:-0.8}" --margin-mm "${MARGIN_MM:-5}"
echo "== scan range $SLURM_ARRAY_TASK_ID done =="
