#!/bin/bash
# CPU Slurm ARRAY job: consensus, components, filter, review images and a first final labelmap
# for every log predicted by both the teacher (data/pseudo) and the student
# (predictions/round2_student). One log per array task.
#
# Usage (from repo root, after scripts/submit_annotation_gold.sh):
#   poetry run wood-seg annotate cases --list                   # indices
#   sbatch --array=0-30%6 scripts/submit_annotation_cases.sh
#   sbatch --array=0 scripts/submit_annotation_cases.sh         # pilot on one log
#SBATCH --job-name=wood-annot-case
#SBATCH --partition=cpu
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg

poetry run wood-seg annotate cases --index "$SLURM_ARRAY_TASK_ID" \
    --review-classes "${REVIEW_CLASSES:-Rot,Insect damage}" --max-per-class "${MAX_PER_CLASS:-80}" \
    --audit-rate "${AUDIT_RATE:-0.0}" --audit-min "${AUDIT_MIN:-1}"
echo "== annotation case $SLURM_ARRAY_TASK_ID done =="
