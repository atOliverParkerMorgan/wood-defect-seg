#!/bin/bash
#SBATCH --job-name=rv6-refine
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv6/logs/%x_%j.log
# Round 4: back up, then bark-refine one log (CASE) with the round-4 code (~/rv6/code).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/rv6/code/src
PY=$(poetry env info -p)/bin/python; WS=$(dirname "$PY")/wood-seg
bash ~/rv6/run/rv6_backup.sh "$CASE" || exit 1
"$WS" annotate bark-refine --only "$CASE" 2>&1 | grep -v Warning | tail -2
python3 -c "import json; d=json.load(open('data/annotation/cases/$CASE/bark/refine.json')); print(json.dumps({k: d[k] for k in ('steps','learn','bark_cm3_before','bark_cm3_after','seconds') if k in d}))"
