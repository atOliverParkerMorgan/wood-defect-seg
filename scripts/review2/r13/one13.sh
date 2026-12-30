#!/bin/bash
#SBATCH --job-name=r13-one
#SBATCH --partition=amd
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
# last13 -> flicker -> audit for one log C after a change of its hand decision
set -euo pipefail; export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=4 MPLBACKEND=Agg; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python; T=~/r13; I=$T/final; O=$T/final2; c=$C
FACES=$I/faces_after LABELS=$I/after/$c.nii.gz $PY $T/last13.py $c $T/pins $I/last; $PY $T/merge13.py $I/after/$c.nii.gz $O/mid/$c.nii.gz $I/last/$c.npz
LABELS=$O/mid/$c.nii.gz $PY ~/rv15/r12/flicker.py $c $O/flicker; $PY $T/merge13.py $O/mid/$c.nii.gz $O/after/$c.nii.gz $O/flicker/$c.npz; LABELS=$O/after/$c.nii.gz $PY $T/faces13.py $c $O/faces_after
LABDIR=$O/after $PY $T/steps_view.py $O/look/${c}_fixed.png DUB_23:455:394:412
