#!/bin/bash
# CPU Slurm ARRAY job: what the near-bark knot step would do to each log (knot/report.json and images
# in the log's case folder; no labels change). Labels change only in `apply`, for logs the user marked
# "apply" on the knot review page (docs/AGENTIC_ANNOTATION.md).
#
# Usage (from repo root):
#   sbatch --array=0-30%6 scripts/submit_knot.sh             # the 31 unannotated logs
#   GOLD=1 sbatch --array=0-20%8 scripts/submit_knot.sh      # the 21 annotated parts (validation)
#   CODE=$HOME/wood-defect-seg-knot sbatch ...               # run another checkout's code on this repo's data
#SBATCH --job-name=wood-knot
#SBATCH --partition=cpu
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --exclude=cf-prod-node-013
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs
export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg
[ -n "${CODE:-}" ] && export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"

poetry run wood-seg annotate knot --index "$SLURM_ARRAY_TASK_ID" ${GOLD:+--gold}
echo "== knot $SLURM_ARRAY_TASK_ID done =="
