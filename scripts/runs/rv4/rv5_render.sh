#!/bin/bash
# Review page with the planes along the log (2026-11-08): the same labels and comparison as page version 7
# (new = the 2026-10-29 labels, before = the 2026-10-27 release); renders of all 52 cases and each log's pins.json.
#SBATCH --job-name=rv5-render
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python OMP_NUM_THREADS=2
rm -rf ~/rv5/page; mkdir -p ~/rv5/page/pins ~/rv5/logs
seq 0 51 | xargs -P 4 -I{} sh -c 'REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv5/page REVIEW_BEFORE=data/release/final_labels_2026-10-27 REVIEW_GOLD_NEW=data/raw/labels_final_v5 "$PY" $HOME/wood-defect-seg-review2/scripts/review2/render.py {} > $HOME/rv5/logs/render_{}.log 2>&1'
for d in data/annotation/cases/*/; do c=$(basename $d); cp -p $d/pins.json ~/rv5/page/pins/$c.json 2>/dev/null; done
grep -l Traceback ~/rv5/logs/render_*.log; ls ~/rv5/page/cases | wc -l; du -sh ~/rv5/page
