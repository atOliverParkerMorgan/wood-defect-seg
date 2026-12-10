#!/bin/bash
#SBATCH --job-name=rv4-shift
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export PYTHONPATH=$HOME/wood-defect-seg-review2/src OMP_NUM_THREADS=2
PY=$(poetry env info -p)/bin/python
ls data/annotation/cases | while read c; do [ -e data/annotation/cases/$c/meta.json ] && echo $c; done | xargs -P 6 -I{} "$PY" ~/rv4/run/shift_check.py {} > ~/rv4/qa/shift_check.jsonl 2> ~/rv4/logs/shift_check.err
echo done
