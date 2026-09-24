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
#SBATCH --mem=62G
#SBATCH --output=slurm_logs/%x_%j.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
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
# Multi-fold ensembles hold every fold's probability map in memory before averaging —
# that's what OOM-killed the export worker with a 6-fold ensemble at --mem=48G.
# Default to 1 concurrent export/preprocessing worker; override with NPS/NPP if needed.
ARGS+=(--nps "${NPS:-1}" --npp "${NPP:-1}" --device "${DEVICE:-cuda}")
[ -n "${DATASET_ID:-}" ] && ARGS+=(--dataset-id "$DATASET_ID")
# Failed cases (usually oversized volumes whose CPU-side export step OOMs regardless of
# fold count or worker concurrency) are now logged and skipped, not fatal to the batch —
# retry them with DEVICE=cpu on scripts/submit_pseudo_cpu_fallback.sh (the amd partition
# has ~500GB RAM vs ~62GB on gpu nodes).

poetry run wood-seg pseudo-label "${ARGS[@]}"
echo "== pseudo-label done =="
