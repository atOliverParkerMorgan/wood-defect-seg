#!/bin/bash
# Review 2 round 2: renders for the page (before = the 2026-10-26 release), pin sheets, QA. ONE job on the amd node.
#SBATCH --job-name=rv3-post
#SBATCH --partition=amd
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --output=/home/morgaoli/rv3/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review2/src
export PY=$(poetry env info -p)/bin/python
export L=~/rv3/logs/post R=~/rv3/run
mkdir -p $L
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
rm -rf ~/rv3/page
seq 0 51 | xargs -P 12 -I{} sh -c 'REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv3/page REVIEW_BEFORE=data/release/final_labels_2026-10-26 REVIEW_GOLD_NEW=data/raw/labels_final_v4 "$PY" $HOME/wood-defect-seg-review2/scripts/review2/render.py {} > $L/render_{}.log 2>&1'
echo "renders done $(date)"
for g in wood_to_bark bark_to_wood insect rot crack knot; do echo $g; done | xargs -P 6 -I{} sh -c '"$PY" $R/pin_sheet.py {} 24 > $L/sheet_{}.log 2>&1'
echo "sheets done $(date)"
export FINAL_RUN_HOME=$HOME/rv3 GOLD_FINAL=data/raw/labels_final_v4 GOLD_PREV=data/raw/labels_final_v3 GOLD_CRACK=data/annotation/gold_crack_v3
seq 0 30 | xargs -P 10 -I{} sh -c '"$PY" $R/qa_log.py log {} > $L/qa_log_{}.log 2>&1'
seq 0 20 | xargs -P 10 -I{} sh -c '"$PY" $R/qa_log.py gold {} > $L/qa_gold_{}.log 2>&1'
python3 $R/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" $R/human_diff.py $LOGS > $L/human_diff.log 2>&1
echo "all done $(date)"
