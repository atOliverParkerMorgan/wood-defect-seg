#!/bin/bash
# last13.py on every log of $O/after -> $O/last (amd)
#SBATCH --job-name=r13-last
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1; cd ~/wood-defect-seg; export PY=$(poetry env info -p)/bin/python O=${O:-$HOME/r13/final}
ls $O/after | grep -o "DUB_[0-9]*" | sort -Vu | xargs -P 31 -I{} bash -c 'FACES=$O/faces_after LABELS=$O/after/{}.nii.gz $PY ~/r13/last13.py {} ~/r13/pins $O/last || echo FAILED {}'
echo "== done"
