#!/bin/bash
# Round 10 (2026-12-02): DUB_36 rebuilt again (edit c10-DUB_36-02) while rv13_post.sh ran: its part of the post again
# (page renders, pins for the page, QA, audit, bark coverage) and the all-log summaries that read it (QA summary, human
# diff, pins_cmp, pin_regress, change spots). After rv13_post.sh and the DUB_36 job.
#SBATCH --job-name=rv13-post36
#SBATCH --partition=cpu
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv13/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/rv13/code_p}
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$CODE/src CODE RUN_HOME=rv13
export REL=data/release/final_labels_2026-12-01/logs
export PY=$(poetry env info -p)/bin/python
export L=~/rv13/logs/post36 R=~/rv4/run
mkdir -p $L
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
I=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json')).index('DUB_36'))")
REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv13/page REVIEW_BEFORE=data/release/final_labels_2026-12-01 REVIEW_GOLD_NEW=data/raw/labels_final_v10 "$PY" $CODE/scripts/review2/render.py $I > $L/render.log 2>&1
cp -p data/annotation/cases/DUB_36/pins.json ~/rv13/page/pins/DUB_36.json
export FINAL_RUN_HOME=$HOME/rv13 GOLD_FINAL=data/raw/labels_final_v10 GOLD_PREV=data/raw/labels_final_v10 GOLD_CRACK=data/annotation/gold_crack_v3
"$PY" $R/qa_log.py log $I > $L/qa_log.log 2>&1
python3 $CODE/scripts/final_labels/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" $R/human_diff.py $LOGS > $L/human_diff.log 2>&1
"$PY" $CODE/scripts/review2/r9/pins_cmp.py > ~/rv13/pins_cmp.txt 2>&1
"$PY" $CODE/scripts/review2/r9/pin_regress.py ~/rv13/pin_regress.json $LOGS > $L/pinreg.log 2>&1
"$PY" $CODE/scripts/review2/r9/change_spots.py ~/rv13/spots.json $LOGS > $L/spots.log 2>&1
"$PY" $CODE/scripts/review2/audit_logs.py data/annotation/cases/DUB_36/final/DUB_36.nii.gz DUB_36 ~/rv13/audit_new > $L/audit.log 2>&1
"$PY" $CODE/scripts/review2/bark_coverage.py ~/rv13/cov/new_in ~/rv13/cov/new DUB_36 > $L/cov.log 2>&1
grep -l Traceback $L/*.log
echo "all done $(date)"
