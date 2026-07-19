#!/bin/bash
# GPU Slurm job: auto-label every unlabeled log (pseudo-labels for self-training
# and/or starting points for 3D Slicer correction). Resumable — resubmit if killed;
# already-predicted cases are skipped.
#
# Usage (from the repo root):
#   UNLABELED=data/raw/unlabeled sbatch scripts/submit_pseudo.sh
#   UNLABELED=... FOLDS="0 1 2 3 4 5" EXP=e03_no_skel sbatch scripts/submit_pseudo.sh
#SBATCH --job-name=wood-pseudo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

echo "== pseudo-label (folds: ${FOLDS:-0}, exp: ${EXP:-base}) on $(hostname) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_compile=0

ARGS=(--input-dir "${UNLABELED:-data/raw/unlabeled}" --output "${OUT:-data/pseudo}" --fold "${FOLDS:-0}")
[ -n "${EXP:-}" ] && ARGS+=(--experiment "$EXP")

poetry run wood-seg pseudo-label "${ARGS[@]}"
echo "== pseudo-label done =="
