#!/bin/bash
# Round 10 (2026-12-02): invariants.py on every log's final labels (LABELS_DIR: a release's logs/ instead), six at a
# time on one node. -> ~/rv13/inv/<case>.json (OUT=~/rv13/<dir> to change).
#SBATCH --job-name=rv13-inv
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv13/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/rv13/code_r}
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 PYTHONPATH=$CODE/src CODE
export PY=$(poetry env info -p)/bin/python OUT=${OUT:-$HOME/rv13/inv} LABELS_DIR=${LABELS_DIR:-}
export SCRIPT=${SCRIPT:-$CODE/scripts/review2/r10/invariants.py}
mkdir -p $OUT
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
echo $LOGS | tr ' ' '\n' | xargs -P 6 -I{} sh -c 'f=${LABELS_DIR:-data/annotation/cases/{}/final}/{}.nii.gz; "$PY" $SCRIPT $f {} $OUT/{}.json 2>&1 | grep -v Warning || echo "FAILED {}"'
echo "all done $(date)"
