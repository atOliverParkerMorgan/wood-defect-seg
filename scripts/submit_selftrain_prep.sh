#!/bin/bash
# CPU Slurm job: combine gold + pseudo-labels into one dataset (gold wins on
# duplicate case ids), then transplant Dataset001's plans onto it instead of
# re-planning — required for --pretrained-weights to load cleanly later.
#
# Usage (from repo root):
#   sbatch scripts/submit_selftrain_prep.sh
#   DATASET_ID=11 SOURCE_DATASET_ID=1 sbatch scripts/submit_selftrain_prep.sh
#SBATCH --job-name=wood-selftrain-prep
#SBATCH --partition=cpu
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --output=slurm_logs/%x_%j.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

echo "== self-training data prep on $(hostname) =="

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"

DATASET_ID="${DATASET_ID:-11}"
SOURCE_DATASET_ID="${SOURCE_DATASET_ID:-1}"
GOLD_IMAGES="${GOLD_IMAGES:-data/raw/images}"
GOLD_LABELS="${GOLD_LABELS:-data/raw/labels}"
PSEUDO_IMAGES="${PSEUDO_IMAGES:-data/pseudo/images}"
PSEUDO_LABELS="${PSEUDO_LABELS:-data/pseudo/labels}"
PLANS="${PLANS:-nnUNetResEncUNetLPlans}"
# Default to 1 worker: nnUNetv2_preprocess's default concurrency (~= cpus-per-task)
# OOM-killed at 62G on a real ~50-case self-training set. Single-worker is much
# slower (~10 min/case) but the 18h budget above covers it comfortably.
NP="${NP:-1}"

echo "== storage preflight =="
df -h "$(dirname "$WOODSEG_DATA_ROOT")" 2>/dev/null || true

# Gold listed first: prepare keeps the FIRST match on a duplicate case id, so a
# promoted/corrected case in GOLD_LABELS automatically supersedes its pseudo copy.
poetry run wood-seg prepare \
    --images "$GOLD_IMAGES" --images "$PSEUDO_IMAGES" \
    --labels "$GOLD_LABELS" --labels "$PSEUDO_LABELS" \
    --dataset-id "$DATASET_ID"

poetry run wood-seg plan --dataset-id "$DATASET_ID" --plans-from "$SOURCE_DATASET_ID" --plans "$PLANS" --np "$NP"

echo "== self-training data prep done: Dataset$(printf '%03d' "$DATASET_ID") ready =="
