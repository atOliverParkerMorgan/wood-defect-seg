#!/bin/bash
# Dry run of final-gold then final-score on all 21 parts (integration-branch code, scratch output), 4 at a time.
#SBATCH --job-name=fr-drygold
#SBATCH --partition=cpu
#SBATCH --time=06:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/final_run/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-final/src
PY=$(poetry env info -p)/bin/python
D=$HOME/final_run/dry
mkdir -p $D/labels_final $D/report
seq 0 20 | xargs -P 4 -I{} sh -c "$(dirname $PY)/wood-seg annotate final-gold --index {} --out $D/labels_final --report $D/report > $D/gold_{}.out 2>&1 || echo FAIL gold {}"
seq 0 20 | xargs -P 4 -I{} sh -c "$(dirname $PY)/wood-seg annotate final-score --index {} --final $D/labels_final --out $D/report > $D/score_{}.out 2>&1 || echo FAIL score {}"
$(dirname $PY)/wood-seg annotate final-score-report --out $D/report
