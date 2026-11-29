#!/bin/bash
# Run one of the scripts/saw or scripts/value scripts over CASES, P at a time (docs/REVIEW_KIT.md):
#   sbatch --export=ALL,SCRIPT=saw/inner_bark_survey.py,OUT=val/saw/ib_survey,CASES="DUB_2 DUB_14",P=4 run.sbatch
#SBATCH --job-name=saw
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --exclude=cf-prod-node-038
#SBATCH --output=/home/morgaoli/val/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/val/code_saw/src
export PY=$(poetry env info -p)/bin/python
NAME=$(basename "$SCRIPT" .py)
mkdir -p "$HOME/$OUT" "$HOME/val/logs/$NAME"
echo "$CASES" | tr " " "\n" | grep -v '^$' | xargs -P "${P:-4}" -I{} sh -c \
  "\"\$PY\" \$HOME/val/code_saw/scripts/$SCRIPT \$HOME/$OUT {} > \$HOME/val/logs/$NAME/{}.log 2>&1 || echo FAILED {}"
echo "done $(date)"
