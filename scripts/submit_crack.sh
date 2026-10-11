#!/bin/bash
# CPU Slurm ARRAY job: crack labels redrawn from the CT, one annotated part per array task
# (docs/superpowers/specs/2026-10-11-crack-labels-design.md).
#
# Usage (from repo root):
#   GOLD=1 sbatch --array=0-20%6 scripts/submit_crack.sh    # gold v2 crack labels -> data/raw/labels_crack_v2/
#   EVAL=1 sbatch --array=0-20%6 scripts/submit_crack.sh    # held-out check per part (after GOLD=1)
#   sbatch --partition=cpu --time=00:20:00 --mem=4G --wrap "poetry run wood-seg annotate crack-eval-report"
#SBATCH --job-name=wood-crack
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --exclude=cf-prod-node-013
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs
export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg

if [ -n "${EVAL:-}" ]; then
  poetry run wood-seg annotate crack-eval --index "$SLURM_ARRAY_TASK_ID"
elif [ -n "${GOLD:-}" ]; then
  poetry run wood-seg annotate crack --gold --index "$SLURM_ARRAY_TASK_ID"
else
  echo "set GOLD=1 or EVAL=1 (the unannotated logs come in Phase 2)" >&2; exit 2
fi
echo "== crack $SLURM_ARRAY_TASK_ID done =="
