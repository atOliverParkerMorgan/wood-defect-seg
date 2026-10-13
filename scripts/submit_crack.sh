#!/bin/bash
# CPU Slurm ARRAY job: crack labels redrawn from the CT, one annotated part per array task
# (docs/superpowers/specs/2026-10-11-crack-labels-design.md).
#
# Usage (from repo root):
#   GOLD=1 sbatch --array=0-20%6 scripts/submit_crack.sh    # gold v2 crack labels -> data/raw/labels_crack_v2/
#   EVAL=1 sbatch --array=0-20%6 scripts/submit_crack.sh    # held-out check per part (after GOLD=1)
#   sbatch --partition=cpu --time=00:20:00 --mem=4G --wrap "poetry run wood-seg annotate crack-eval-report"
#   sbatch --array=0-30%6 scripts/submit_crack.sh           # the 31 logs: redraw, possible misses, review images
#   sbatch --partition=cpu --time=01:00:00 --mem=8G --wrap "poetry run wood-seg annotate crack-report"
#   APPLY=1 sbatch --array=0-30%6 scripts/submit_crack.sh   # mark applied (approved + unreviewed; flagged held), rebuild
# A task killed with SIGTERM (FAILED 0:15) was hit by another job of yours ending on the node: resubmit it.
#SBATCH --job-name=wood-crack
#SBATCH --partition=cpu
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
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
elif [ -n "${APPLY:-}" ]; then
  poetry run wood-seg annotate crack-apply --index "$SLURM_ARRAY_TASK_ID"
else
  poetry run wood-seg annotate crack --index "$SLURM_ARRAY_TASK_ID"
fi
echo "== crack $SLURM_ARRAY_TASK_ID done =="
