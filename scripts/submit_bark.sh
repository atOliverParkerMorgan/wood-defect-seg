#!/bin/bash
# CPU Slurm ARRAY job: candidate bark/wood boundaries for one log per array task
# (bark/boundary.npz, sectors.json, qa.png in the log's case folder).
#
# Usage (from repo root):
#   sbatch --array=0-30%6 scripts/submit_bark.sh            # the 31 unannotated logs
#   GOLD=1 sbatch --array=0-20%6 scripts/submit_bark.sh     # the 21 annotated parts (gold v2)
#   APPLY=1 sbatch --array=0-30%6 scripts/submit_bark.sh    # after review: write the chosen bark
#                                                           # into the final labels (GOLD=1: gold v2)
# A log with too few confident bark examples stops with a message; rerun it after the others.
#SBATCH --job-name=wood-bark
#SBATCH --partition=cpu
#SBATCH --time=03:00:00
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

CMD=bark
[ -n "${APPLY:-}" ] && CMD=bark-apply
poetry run wood-seg annotate "$CMD" --index "$SLURM_ARRAY_TASK_ID" ${GOLD:+--gold}
echo "== bark $SLURM_ARRAY_TASK_ID done =="
