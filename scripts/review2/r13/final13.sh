#!/bin/bash
# Round 13, last part for all logs in one amd job: labels after the verdicts + reviewed fixes [+ hand edits] -> one class per cavity -> flicker (always last) -> audits.
# V=dir (verdict/CASE.nii.gz)  F=dir (fix/<step>/CASE.npz)  E=dir of further edits (CASE.npz, optional)  O=out dir
#SBATCH --job-name=r13-final
#SBATCH --partition=amd
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=2 MPLBACKEND=Agg; cd ~/wood-defect-seg; export PY=$(poetry env info -p)/bin/python T=~/r13 B=${B:-$HOME/rv15/after} V F E=${E:-/none} O
mkdir -p $O/{mid,mid2,whole,flicker,after,faces_after}
one() { set -euo pipefail; c=$1; $PY $T/merge13.py $V/$c.nii.gz $O/mid/$c.nii.gz $F/{ignore,knot,bark,tunnel,caps}/$c.npz $E/$c.npz
  $PY $T/whole13.py $c $B/$c.nii.gz $O/mid/$c.nii.gz $T/pins $O/whole; $PY $T/merge13.py $O/mid/$c.nii.gz $O/mid2/$c.nii.gz $O/whole/$c.npz
  LABELS=$O/mid2/$c.nii.gz $PY ~/rv15/r12/flicker.py $c $O/flicker
  $PY $T/merge13.py $O/mid2/$c.nii.gz $O/after/$c.nii.gz $O/flicker/$c.npz; LABELS=$O/after/$c.nii.gz $PY $T/faces13.py $c $O/faces_after; echo "== done $c"; }
export -f one; ls $V | grep -o "DUB_[0-9]*" | sort -Vu | xargs -P 16 -I{} bash -c 'one {} || echo "== FAILED {}"'
echo "== all done $(date)"
