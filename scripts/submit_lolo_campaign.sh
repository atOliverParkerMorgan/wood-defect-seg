#!/bin/bash
# Slurm ARRAY job: every experiment x every leave-one-log-out fold, in one grid.
#
# The July 2026 grid compared configurations on ONE fold, and the two fold sweeps that did
# run used nnU-Net's random split over sub-volumes rather than the leave-one-log-out split
# this repo can generate, so sections of the same log sat on both sides of the split. This
# script is the replacement: every configuration, every real fold, one submission.
#
# The array index is decomposed as (experiment, fold), so it must cover
# <number of experiments> x <number of folds>. Both are printed by the preflight below;
# if the bound is wrong the job fails loudly instead of training a fold that does not exist.
#
# Usage (from the repo root, AFTER `DATASET_ID=2 sbatch scripts/submit_prep.sh`):
#   DATASET_ID=2 NFOLDS=5 sbatch --array=0-54%8 scripts/submit_lolo_campaign.sh
#   DATASET_ID=2 NFOLDS=5 sbatch --array=30-34 scripts/submit_lolo_campaign.sh   # one config
#
# Budget, from the measured per-epoch times in slurm_logs/: the nine original configs sum to
# 2130 s/epoch, so one fold of all of them is ~148 GPU-hours at 250 epochs. Eleven configs
# over five folds is roughly 800 GPU-hours, about 4 days of wall clock at %8.
#SBATCH --job-name=wood-lolo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

DATASET_ID="${DATASET_ID:-2}"
NFOLDS="${NFOLDS:-5}"
LIST=experiments/experiments.txt

mapfile -t EXPS < <(grep -vE '^\s*(#|$)' "$LIST")
N_EXPS=${#EXPS[@]}
N_TASKS=$((N_EXPS * NFOLDS))

if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_TASKS" ]; then
  echo "FATAL: array index $SLURM_ARRAY_TASK_ID >= $N_TASKS ($N_EXPS experiments x $NFOLDS folds)."
  echo "       Fix the --array bound; do not let a task run outside the grid."
  exit 1
fi

EXP="${EXPS[$((SLURM_ARRAY_TASK_ID / NFOLDS))]}"
FOLD=$((SLURM_ARRAY_TASK_ID % NFOLDS))

echo "== task $SLURM_ARRAY_TASK_ID -> '$EXP' fold $FOLD of $NFOLDS (dataset $DATASET_ID) on $(hostname) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_compile=0

# Refuse the run if this fold is not in splits_final.json. nnU-Net's fallback for a missing
# fold is a silent random 80:20 split over every case, which is a different protocol; that
# fallback is what manufactured the spurious sixth "fold" in the July 2026 sweeps.
poetry run python scripts/check_fold.py --dataset-id "$DATASET_ID" --fold "$FOLD"

poetry run wood-seg train \
  --fold "$FOLD" --experiment "$EXP" --dataset-id "$DATASET_ID" --device cuda

echo "== done: $EXP fold $FOLD =="
