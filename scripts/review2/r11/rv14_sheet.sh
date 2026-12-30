#!/bin/bash
# Round 11 (2026-12-13): review images of every log (sheet.py), six at a time on one node.
#   LABELS_DIR=data/release/final_labels_2026-12-02/logs CASES="DUB_10 DUB_12" sbatch rv14_sheet.sh
#SBATCH --job-name=rv14-sheet
#SBATCH --partition=cpu
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv14/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/rv14/code}
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 PYTHONPATH=$CODE/src CODE
export PY=$(poetry env info -p)/bin/python OUT=${OUT:-$HOME/rv14/sheets} LABELS_DIR=${LABELS_DIR:-data/release/final_labels_2026-12-02/logs}
export SCRIPT=${SCRIPT:-$CODE/scripts/review2/r11/sheet.py} N=${N:-10}
mkdir -p $OUT
LOGS=${CASES:-$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")}
echo $LOGS | tr ' ' '\n' | xargs -P ${P:-6} -I{} sh -c '"$PY" $SCRIPT $LABELS_DIR/{}.nii.gz {} $OUT $N 2>&1 | grep -v Warning || echo "FAILED {}"'
echo "all done $(date)"
