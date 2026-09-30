#!/bin/bash
# CPU Slurm job: run the annotation pipeline on the annotated logs (held-out predictions only),
# then train the real-vs-spurious component filter.
#
# Usage (from repo root):
#   sbatch scripts/submit_annotation_gold.sh
#   COMPARE_ALL=0 sbatch scripts/submit_annotation_gold.sh     # skip the 12-voter comparison
#SBATCH --job-name=wood-annot-gold
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=62G
#SBATCH --output=slurm_logs/%x_%j.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg

ARGS=(--jobs "${JOBS:-4}" --render-per-class "${RENDER:-2}")
[ "${COMPARE_ALL:-1}" = "0" ] && ARGS+=(--no-compare-all)

poetry run wood-seg annotate gold-benchmark "${ARGS[@]}"
poetry run wood-seg annotate train-filter
echo "== gold benchmark + filter done =="
