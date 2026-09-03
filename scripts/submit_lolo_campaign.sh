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

# A full 11-config x 5-fold campaign checkpoints ~55 folds x up to 3 files each (latest /
# best / final, each carrying full Adam optimizer state alongside the weights), which is
# 100+ GB and does not fit a typical $HOME quota. The August 2026 campaign (job 11664)
# filled $HOME partway through and every task launched afterwards died in ~2s on
# "OSError: [Errno 122] Disk quota exceeded" before it could even open its output
# directory -- 40 of 55 tasks lost to one unset environment variable. Point
# WOODSEG_DATA_ROOT at scratch/project storage, not $HOME, and this preflight refuses to
# launch training at all when free space looks too low to be worth trying.
echo "== storage preflight (data root: $WOODSEG_DATA_ROOT) =="
df -h "$(dirname "$WOODSEG_DATA_ROOT")" 2>/dev/null || true
quota -s 2>/dev/null || echo "(no quota command / not quota-managed)"

MIN_FREE_KB=$((10 * 1024 * 1024))  # 10 GB floor -- one fold's checkpoints, not a full run
AVAIL_KB=$(df --output=avail -k "$(dirname "$WOODSEG_DATA_ROOT")" 2>/dev/null | tail -1 | tr -d ' ')
if [ -n "${AVAIL_KB:-}" ] && [ "$AVAIL_KB" -lt "$MIN_FREE_KB" ]; then
  echo "FATAL: only ${AVAIL_KB} KB free under $(dirname "$WOODSEG_DATA_ROOT"), need at least ${MIN_FREE_KB} KB."
  echo "       Refusing to start training that will just die mid-run on disk quota."
  echo "       Set WOODSEG_DATA_ROOT to scratch/project storage (see docs/CLUSTER.md) and retry."
  exit 1
fi

# Refuse the run if this fold is not in splits_final.json. nnU-Net's fallback for a missing
# fold is a silent random 80:20 split over every case, which is a different protocol; that
# fallback is what manufactured the spurious sixth "fold" in the July 2026 sweeps.
poetry run python scripts/check_fold.py --dataset-id "$DATASET_ID" --fold "$FOLD"

poetry run wood-seg train \
  --fold "$FOLD" --experiment "$EXP" --dataset-id "$DATASET_ID" --device cuda

echo "== done: $EXP fold $FOLD =="
