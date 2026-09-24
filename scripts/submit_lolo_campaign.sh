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
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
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
# WOODSEG_DATA_ROOT at scratch/project storage, not $HOME.
#
# This preflight is deliberately WARN, not FATAL, on anything it cannot positively confirm.
# An earlier version used `df --output=avail` and let a pipeline failure hit `set -e`
# silently -- the September 2026 job 11802 died on exactly that, between the quota line and
# check_fold.py's own output, with no error message at all, because /scratch was not visible
# from the compute node the array task landed on. Refusing to guess wrong is more important
# here than refusing to guess at all: a false "not enough space" abort costs one job slot, a
# false "plenty of space" silent skip loses a whole array's worth of them, and a script that
# silently dies on a `df` quirk looks exactly like the first but is actually the second.
echo "== storage preflight (data root: $WOODSEG_DATA_ROOT) =="
DATA_PARENT="$(dirname "$WOODSEG_DATA_ROOT")"
if [ ! -d "$DATA_PARENT" ]; then
  echo "WARNING: $DATA_PARENT does not exist on $(hostname)."
  echo "         If WOODSEG_DATA_ROOT points at storage only the frontend can see (e.g. a"
  echo "         node-local /scratch rather than a cluster-shared one), every task will"
  echo "         fail here or in the training step itself. Verify from a compute node,"
  echo "         not just the frontend, before trusting this path."
else
  df -h "$DATA_PARENT" 2>/dev/null || echo "WARNING: df failed on $DATA_PARENT despite it existing."
fi
quota -s 2>/dev/null || echo "(no quota command / not quota-managed on this cluster)"

MIN_FREE_KB=$((10 * 1024 * 1024))  # 10 GB floor -- one fold's checkpoints, not a full run
# -Pk is the POSIX-portable df form (single-line, kilobyte blocks) -- unlike --output=avail
# it works on BusyBox/older coreutils too. `|| true` stops a df failure from taking the
# whole script down via set -e -o pipefail; an empty AVAIL_KB just skips the space check.
AVAIL_KB="$(df -Pk "$DATA_PARENT" 2>/dev/null | awk 'NR==2{print $4}' || true)"
if [ -z "${AVAIL_KB:-}" ]; then
  echo "NOTE: could not determine free space under $DATA_PARENT -- proceeding without the check."
elif [ "$AVAIL_KB" -lt "$MIN_FREE_KB" ] 2>/dev/null; then
  echo "FATAL: only ${AVAIL_KB} KB free under $DATA_PARENT, need at least ${MIN_FREE_KB} KB."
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

# checkpoint_latest.pth exists only to resume interrupted training. Once a fold finishes
# successfully it is a redundant copy of checkpoint_final.pth's job with none of its
# evaluation purpose, and nnU-Net writes all three checkpoint files (latest / best / final)
# with full optimizer state, so this is close to a third of a completed fold's disk
# footprint. Across ~55 folds that is the difference between fitting a storage budget and
# not -- this is what accumulated to fill $HOME in the August 2026 campaign.
DS_NAME="Dataset$(printf '%03d' "$DATASET_ID")_WoodDefects"
CKPT_DIR="$WOODSEG_DATA_ROOT/nnUNet_results/$DS_NAME/nnUNetTrainerWoodDefect_${EXP}__nnUNetResEncUNetLPlans__3d_fullres/fold_${FOLD}"
if [ -f "$CKPT_DIR/checkpoint_final.pth" ] && [ -f "$CKPT_DIR/checkpoint_latest.pth" ]; then
  rm -f "$CKPT_DIR/checkpoint_latest.pth"
  echo "== cleaned up checkpoint_latest.pth for $EXP fold $FOLD =="
fi

echo "== done: $EXP fold $FOLD =="
