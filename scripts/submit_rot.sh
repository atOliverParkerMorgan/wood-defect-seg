#!/bin/bash
# CPU Slurm ARRAY job: rot levels, objects and review images for one log per array task
# (rot/ in the log's case folder; GOLD=1: the 21 annotated parts, in data/annotation/gold_rot/).
#
# Usage (from the data checkout; CODE= another worktree's code, optional):
#   sbatch --array=0-30%6 scripts/submit_rot.sh
#   GOLD=1 sbatch --array=0-20%6 scripts/submit_rot.sh
#   APPLY=1 sbatch --array=0-30%6 scripts/submit_rot.sh     # rebuild final labels with the chosen levels
#SBATCH --job-name=wood-rot
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs
export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
[ -n "${CODE:-}" ] && export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg

if [ -n "${APPLY:-}" ]; then
  poetry run wood-seg annotate rot-apply --index "$SLURM_ARRAY_TASK_ID"
else
  poetry run wood-seg annotate rot --index "$SLURM_ARRAY_TASK_ID" ${GOLD:+--gold}
fi
echo "== rot $SLURM_ARRAY_TASK_ID done =="
