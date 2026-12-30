#!/bin/bash
# Views of the largest changes of each fix step, all logs in parallel: FIX=dir (fix steps, verdict/) OUT=dir PICKS="step:N:cap ..."
#SBATCH --job-name=r13-view
#SBATCH --partition=amd
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python; mkdir -p $OUT; export LABDIR=${L:-$HOME/rv15/after}
for p in $PICKS; do
  IFS=: read st n cap <<< "$p"; items=$($PY ~/r13/pick13.py $FIX $st $n $cap 2>/dev/null); steps=verdict,ignore,knot,bark,tunnel,caps; steps=${steps%%$st*}$st
  k=0; for c in $(tr ' ' '\n' <<< "$items" | cut -d: -f1 | sort -u); do
    (H=60; D=90; [[ $st == tunnel || $st == caps ]] && H=30 D=50; HALF=$H DZ=$D $PY ~/r13/fixview.py $OUT/${st}_$c.png $FIX $steps $(tr ' ' '\n' <<< "$items" | grep "^$c:")) &
  done
done; wait; echo "== done $(date)"
