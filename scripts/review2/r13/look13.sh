#!/bin/bash
#SBATCH --job-name=r13-look
#SBATCH --partition=amd
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python; mkdir -p $OUT
for c in $(tr " " "\n" <<< "$ITEMS" | cut -d: -f1 | sort -u); do for k in before after; do
  D=$([ $k = before ] && echo $HOME/rv15/after || echo $HOME/r13/final/after); LABDIR=$D $PY ~/r13/steps_view.py $OUT/${c}_$k.png $(tr " " "\n" <<< "$ITEMS" | grep "^$c:") & done; done; wait; echo done
