#!/bin/bash
# CPU Slurm ARRAY job (amd partition, ~500GB RAM/node) — fallback for pseudo-label
# cases that OOM on GPU nodes (~62GB RAM ceiling) even in isolation. One array task
# per case in the FULL sorted unlabeled list, same indexing as submit_pseudo_array.sh
# — already-staged cases (skip_existing) resolve instantly, so only the true
# failures actually run CPU inference.
#
# Array-per-case (not one sequential job) matters here specifically because amd's
# MaxTime is only 6h (see docs/CLUSTER.md) — sharing that 6h budget across many
# slow CPU-inference cases in one job would likely run out; each task gets its own
# 6h window instead.
#
# Usage (from repo root, after checking which array indices FAILED in
# slurm_logs/wood-pseudo-arr_<jobid>_*.log) — target just the failed indices
# directly (only 1 node exists here, so there's no reason to re-scan everything):
#   UNLABELED=data/raw/unlabeled EXP=e06_blob sbatch --array=2,4,7,8,10,13,14,15,18,22,23,26,30 \
#     scripts/submit_pseudo_cpu_fallback.sh
# If a case doesn't finish inside 4h, it gets killed by the time limit (not OOM) —
# a different failure mode with no further fallback on this cluster; at that point
# the pragmatic move is hand-labeling that specific log directly in Slicer instead
# of chasing an auto-generated starting point for it.
#SBATCH --job-name=wood-pseudo-cpu
#SBATCH --partition=amd
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --output=slurm_logs/%x_%A_%a.log
# amd's MaxTime is a hard 4h (confirmed via `scontrol show partition amd` — the
# publicly documented "6h" was stale/wrong, scontrol is authoritative). This
# partition currently has exactly ONE node (cf-prod-node-051, TotalNodes=1), so
# array tasks are serialized no matter what %N throttle is set — use the whole
# node's 64 CPUs per task since nothing else can run alongside it here anyway.

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

echo "== pseudo-label CPU fallback array task $SLURM_ARRAY_TASK_ID (exp: ${EXP:-base}) on $(hostname) =="

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-64}"
export nnUNet_compile=0

ARGS=(--input-dir "${UNLABELED:-data/raw/unlabeled}" --index "$SLURM_ARRAY_TASK_ID"
      --output "${OUT:-data/pseudo}" --fold "${FOLDS:-0}" --nps 1 --npp 1 --device cpu)
[ -n "${EXP:-}" ] && ARGS+=(--experiment "$EXP")
[ -n "${DATASET_ID:-}" ] && ARGS+=(--dataset-id "$DATASET_ID")

poetry run wood-seg pseudo-label-one "${ARGS[@]}"
echo "== array task $SLURM_ARRAY_TASK_ID done =="
