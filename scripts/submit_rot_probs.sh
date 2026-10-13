#!/bin/bash
# GPU Slurm ARRAY job (rot, stage 1): each array task re-predicts the annotated parts one held-out
# fold left out, with probabilities saved, and keeps uint8 rot/knot/crack maps plus the raw label in
# data/annotation/rot_probs/<d2|d11>/. Tasks 0-4: Dataset002 folds 0-4; 5-9: Dataset011 folds 31-35.
#
# Usage (from the data checkout, with the code of another worktree if needed):
#   sbatch --array=0-9%4 scripts/submit_rot_probs.sh
#   CODE=~/wood-defect-seg-rot sbatch --array=0-9%4 ~/wood-defect-seg-rot/scripts/submit_rot_probs.sh
#SBATCH --job-name=wood-rot-probs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs
export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
[ -n "${CODE:-}" ] && export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

poetry run wood-seg annotate rot-probs --index "$SLURM_ARRAY_TASK_ID"
echo "== rot-probs $SLURM_ARRAY_TASK_ID done =="
