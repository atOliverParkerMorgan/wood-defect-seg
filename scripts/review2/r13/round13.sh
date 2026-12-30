#!/bin/bash
# Round 13, one log per task: verdicts -> flat faces -> fixes -> flicker (last) -> audits of the result. sbatch --array=0-30 round13.sh
#SBATCH --job-name=r13-round
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=58G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/r13/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=4 MPLBACKEND=Agg; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python
c=$(ls data/annotation/cases | grep DUB_ | sort -V | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p"); R=${R:-$HOME/r13/round}; T=~/r13; mkdir -p $R/{verdict,faces,fix,mid,flicker,after,faces_after}
LABELS=${L:-$HOME/rv15/after}/$c.nii.gz $PY $T/verdict13.py $c $T/verdict_edits $R/verdict
export LABELS=$R/verdict/$c.nii.gz; $PY $T/faces13.py $c $R/faces; $PY $T/fix13.py $c $R/faces $R/fix 2> >(grep -v Warn >&2)
$PY $T/merge13.py $LABELS $R/mid/$c.nii.gz $R/fix/{ignore,knot,bark,tunnel,caps}/$c.npz
LABELS=$R/mid/$c.nii.gz $PY ~/rv15/r12/flicker.py $c $R/flicker
$PY $T/merge13.py $R/mid/$c.nii.gz $R/after/$c.nii.gz $R/flicker/$c.npz; LABELS=$R/after/$c.nii.gz $PY $T/faces13.py $c $R/faces_after
rm $R/mid/$c.nii.gz; echo "== done $c"
