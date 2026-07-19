#!/bin/bash
# Slurm ARRAY job: train every cross-validation fold of ONE configuration.
# The resulting per-fold models form the ensemble used for the best auto-labels
# (predict/pseudo-label with --fold "0 1 2 3 4 5").
#
# Folds are leave-one-log-out: one fold per source log (6 labeled logs -> folds 0-5).
# Adjust --array if the number of logs changes.
#
# Usage (from the repo root):
#   EXP=e03_no_skel sbatch scripts/submit_folds.sh        # an experiment config
#   sbatch scripts/submit_folds.sh                        # base config
#   DATASET_ID=11 sbatch scripts/submit_folds.sh          # e.g. the gold+pseudo dataset
#   PRETRAINED=path/to/checkpoint_final.pth sbatch ...    # fine-tune from a checkpoint
#SBATCH --job-name=wood-folds
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-5
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

echo "== fold $SLURM_ARRAY_TASK_ID (exp: ${EXP:-base}, dataset: ${DATASET_ID:-1}) on $(hostname) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_compile=0

ARGS=(--fold "$SLURM_ARRAY_TASK_ID" --dataset-id "${DATASET_ID:-1}" --device cuda)
[ -n "${EXP:-}" ] && ARGS+=(--experiment "$EXP")
[ -n "${PRETRAINED:-}" ] && ARGS+=(--pretrained-weights "$PRETRAINED")

poetry run wood-seg train "${ARGS[@]}"
echo "== done: fold $SLURM_ARRAY_TASK_ID =="
