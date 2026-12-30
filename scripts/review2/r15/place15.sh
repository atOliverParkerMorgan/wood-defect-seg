#!/bin/bash
# place15.py for a list file: each line "NAME PLACE PLACE ...".  F=<list> O=<out dir> [LABDIR HALF SPAN] sbatch place15.sh
#SBATCH --job-name=r15-place
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --exclude=cf-prod-node-0[21-26],cf-prod-node-038
#SBATCH --time=00:20:00
#SBATCH --output=/home/morgaoli/r15/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg; cd ~/wood-defect-seg; export PY=$(poetry env info -p)/bin/python; mkdir -p $O
grep -v '^$' $F | xargs -P 12 -L1 bash -c '"$PY" ~/r15/place15.py $O/$0.png "$@" && echo ok $0'
echo "== done $(date)"
