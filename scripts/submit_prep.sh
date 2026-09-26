#!/bin/bash
# CPU-only Slurm job: build the raw dataset (prepare) then plan + preprocess (plan).
# Neither step needs a GPU, so this runs on the `cpu` partition — NOT on the frontend
# and NOT wasting a GPU. Run this once before submitting training.
#
# Usage (from the repo root):
#   sbatch scripts/submit_prep.sh
#   IMAGES=data/raw/images LABELS=data/raw/labels sbatch scripts/submit_prep.sh
#   DATASET_ID=2 sbatch scripts/submit_prep.sh    # build a NEW dataset, leaving 001 intact
#SBATCH --job-name=wood-prep
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%j.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

echo "== prepare + plan on $(hostname) (partition: ${SLURM_JOB_PARTITION:-?}) =="

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"

# Preprocessing writes many GB of blosc2 files. If the target filesystem fills up,
# nnU-Net dies with a cryptic "blosc2 Error while setting the slice" — so surface
# free space and quota up front.
echo "== storage preflight (data root: $WOODSEG_DATA_ROOT) =="
df -h "$(dirname "$WOODSEG_DATA_ROOT")" 2>/dev/null || true
quota -s 2>/dev/null || echo "(no quota command / not quota-managed)"

IMAGES="${IMAGES:-data/raw/images}"
LABELS="${LABELS:-data/raw/labels}"
# NP: lower (e.g. NP=1) to reduce peak RAM / concurrent disk writes if plan crashes.
PLAN_ARGS=()
[ -n "${NP:-}" ] && PLAN_ARGS+=(--np "$NP")

# DATASET_ID builds a separate dataset instead of overwriting the default one, so an
# existing set of results stays comparable against whatever the new prep produces.
PREP_ARGS=(--images "$IMAGES" --labels "$LABELS")
[ -n "${DATASET_ID:-}" ] && PREP_ARGS+=(--dataset-id "$DATASET_ID")
[ -n "${DATASET_ID:-}" ] && PLAN_ARGS+=(--dataset-id "$DATASET_ID")

poetry run wood-seg prepare "${PREP_ARGS[@]}"
poetry run wood-seg plan "${PLAN_ARGS[@]}"

# nnU-Net writes its own random splits_final.json on the first training call, and the
# trainer's auto-splits path only fills that file in when it is ABSENT. So generate the
# leave-one-log-out split now, before any training touches this dataset.
poetry run wood-seg gen-splits ${DATASET_ID:+--dataset-id "$DATASET_ID"}
poetry run python scripts/check_fold.py --dataset-id "${DATASET_ID:-1}"
echo "== prepare + plan done =="
