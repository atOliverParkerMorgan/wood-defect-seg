#!/bin/bash
# GPU Slurm ARRAY job (rot, stage 2): each task re-predicts one of the 31 logs with one voter's
# 5-fold ensemble (tasks 0-30: Dataset002 e02_baseline, 31-61: Dataset011 e02_baseline), exactly as
# its stored voter was made but without the rot->crack rule, into data/annotation/rot_stage2/<d2|d11>/.
# Then (CPU) `annotate rot-stage2-finish` checks each against its stored voter and sets
# meta["raw_voters"], and `annotate rot` rebuilds the rot levels with the enclosed convention (Q3).
#
# Usage (from the data checkout, with the code of another worktree if needed):
#   CODE=~/wood-defect-seg-rot sbatch --array=0-61%8 ~/wood-defect-seg-rot/scripts/submit_rot_stage2.sh
#SBATCH --job-name=wood-rot-stage2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs
export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
[ -n "${CODE:-}" ] && export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_compile=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

poetry run wood-seg annotate rot-stage2 --index "$SLURM_ARRAY_TASK_ID"
echo "== rot-stage2 $SLURM_ARRAY_TASK_ID done =="
