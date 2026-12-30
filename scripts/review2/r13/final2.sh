#!/bin/bash
# Round 13, closing pass: $I/after + $I/last (last13.py) -> flicker (always last) -> face audit, in $O; then before/after views of ITEMS.
#SBATCH --job-name=r13-final2
#SBATCH --partition=amd
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg; cd ~/wood-defect-seg; export PY=$(poetry env info -p)/bin/python T=~/r13 I=${I:-$HOME/r13/final} O=${O:-$HOME/r13/final2}
mkdir -p $O/{mid,flicker,after,faces_after,look}
one() { set -euo pipefail; c=$1; $PY $T/merge13.py $I/after/$c.nii.gz $O/mid/$c.nii.gz $I/last/$c.npz
  LABELS=$O/mid/$c.nii.gz $PY ~/rv15/r12/flicker.py $c $O/flicker
  $PY $T/merge13.py $O/mid/$c.nii.gz $O/after/$c.nii.gz $O/flicker/$c.npz; LABELS=$O/after/$c.nii.gz $PY $T/faces13.py $c $O/faces_after; echo "== done $c"; }
export -f one; ls $I/after | grep -o "DUB_[0-9]*" | sort -Vu | xargs -P 20 -I{} bash -c 'one {} || echo "== FAILED {}"'
for c in $(tr " " "\n" <<< "$ITEMS" | cut -d: -f1 | sort -u); do for k in before after; do
  D=$([ $k = before ] && echo $I/after || echo $O/after); LABDIR=$D $PY $T/steps_view.py $O/look/${c}_$k.png $(tr " " "\n" <<< "$ITEMS" | grep "^$c:") & done; done; wait
echo "== all done $(date)"
