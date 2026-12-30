#!/bin/bash
# The state $IN with the hand edits of ~/r15/hand3 on it -> $O/after (the other logs are links)
#SBATCH --job-name=r15-prep
#SBATCH --partition=amd
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/r15/logs/%x_%j.log
set -e; export PATH="$HOME/.local/bin:$PATH"; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python; mkdir -p $O/after; ln -sfn $IN/after/*.nii.gz $O/after/
for f in ~/r15/hand3/*_hand.npz; do c=$(basename $f _hand.npz); rm $O/after/$c.nii.gz; $PY ~/r13/merge13.py $IN/after/$c.nii.gz $O/after/$c.nii.gz $f; done; ls $O/after | wc -l
