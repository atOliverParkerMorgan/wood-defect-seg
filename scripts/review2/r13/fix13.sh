#!/bin/bash
# Round 13 fixes on all logs, one amd job.
#SBATCH --job-name=r13-fix
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1; cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python L=${L:-$HOME/rv15/after} O=${O:-$HOME/r13/fix} FACES=${FACES:-$HOME/r13/faces}
ls $L | grep -o "DUB_[0-9]*" | sort -Vu | xargs -P 31 -I{} bash -c 'LABELS=$L/{}.nii.gz "$PY" ~/r13/fix13.py {} $FACES $O'
echo "== done $(date)"
