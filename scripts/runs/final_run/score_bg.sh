#!/bin/bash
# Gold check of the background step: all 21 parts on one exclusive node, 4 at a time. TAG names the output dir.
#SBATCH --job-name=fr-scorebg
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
rm -f ~/final_run/score_bg/*.json
seq 0 20 | xargs -P 4 -I{} sh -c "$PY ~/final_run/score_bg.py {} > ~/final_run/logs/scorebg_{}.out 2>&1 || echo FAIL {}"
echo "== scorebg done: $(ls ~/final_run/score_bg/*.json | wc -l)/21"
