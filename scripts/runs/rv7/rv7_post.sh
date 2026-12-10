#!/bin/bash
# Round 5 (2026-11-14), after the 31 logs (rv7_log.sh) and the gold (rv7_gold.sh): page renders (new = the rebuilt
# labels and labels_final_v7, before = the 2026-11-12 release), each log's pins.json for the page, QA. One exclusive node.
#SBATCH --job-name=rv7-post
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv7/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$HOME/rv7/code/src
export PY=$(poetry env info -p)/bin/python
export L=~/rv7/logs/post R=~/rv4/run
mkdir -p $L
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
rm -rf ~/rv7/page; mkdir -p ~/rv7/page/pins
seq 0 51 | xargs -P 4 -I{} sh -c 'REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv7/page REVIEW_BEFORE=data/release/final_labels_2026-11-12 REVIEW_GOLD_NEW=data/raw/labels_final_v7 "$PY" $HOME/rv7/code/scripts/review2/render.py {} > $L/render_{}.log 2>&1'
echo "renders done $(date)"; grep -l Traceback $L/render_*.log
for c in $LOGS; do cp -p data/annotation/cases/$c/pins.json ~/rv7/page/pins/$c.json 2>/dev/null; done
export FINAL_RUN_HOME=$HOME/rv7 GOLD_FINAL=data/raw/labels_final_v7 GOLD_PREV=data/raw/labels_final_v6 GOLD_CRACK=data/annotation/gold_crack_v3
seq 0 30 | xargs -P 4 -I{} sh -c '"$PY" $R/qa_log.py log {} > $L/qa_log_{}.log 2>&1'
seq 0 20 | xargs -P 4 -I{} sh -c '"$PY" $R/qa_log.py gold {} > $L/qa_gold_{}.log 2>&1'
python3 $R/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" $R/human_diff.py $LOGS > $L/human_diff.log 2>&1
echo "all done $(date)"
