#!/bin/bash
# GPU Slurm ARRAY job: predict ONE unlabeled log per array task, each in its own
# fresh process/allocation.
#
# Fixes two things vs. the single long-running loop (submit_pseudo.sh):
#  - each case starts with a clean process — no leftover memory pressure from a
#    prior case in the same job. Identically-sized cases (DUB_12/14/16/17/18/19,
#    all ~600-625 patches) were succeeding and failing inconsistently in one long
#    job, which pointed at cross-case state, not intrinsic per-case size.
#  - cases run in PARALLEL across GPU nodes (capped by %N) instead of one at a
#    time — much faster wall-clock for ~30 cases.
#
# Usage (from repo root):
#   N=$(poetry run python -c "from wood_seg.inference.pseudo_label import iter_unlabeled; print(len(list(iter_unlabeled('data/raw/unlabeled'))))")
#   UNLABELED=data/raw/unlabeled EXP=e06_blob sbatch --array=0-$((N-1))%4 scripts/submit_pseudo_array.sh
#
# Cases that still fail even in isolation (genuinely oversized — the export/resample
# step needs more RAM than the volume allows, independent of fold count or worker
# concurrency) can be retried with SPLIT=2 (predicts in longitudinal chunks, stitches
# the labels back together — much faster than the amd-partition CPU fallback, which is
# ~100x slower and often can't finish within its 4h cap for these volumes anyway):
#   UNLABELED=data/raw/unlabeled EXP=e06_blob SPLIT=2 \
#     sbatch --array=2,4,7,8,10,13,14,15,18,22,23,26,30 scripts/submit_pseudo_array.sh
#SBATCH --job-name=wood-pseudo-arr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

echo "== pseudo-label array task $SLURM_ARRAY_TASK_ID (exp: ${EXP:-base}) on $(hostname) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_compile=0

ARGS=(--input-dir "${UNLABELED:-data/raw/unlabeled}" --index "$SLURM_ARRAY_TASK_ID"
      --output "${OUT:-data/pseudo}" --fold "${FOLDS:-0}" --nps 1 --npp 1
      --device "${DEVICE:-cuda}" --split "${SPLIT:-1}" --overlap "${OVERLAP:-20}")
[ -n "${EXP:-}" ] && ARGS+=(--experiment "$EXP")
[ -n "${DATASET_ID:-}" ] && ARGS+=(--dataset-id "$DATASET_ID")

poetry run wood-seg pseudo-label-one "${ARGS[@]}"
echo "== array task $SLURM_ARRAY_TASK_ID done =="
