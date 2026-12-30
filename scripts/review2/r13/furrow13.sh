#!/bin/bash
# Defect labels on open air, all logs (audit only), three logs at a time per node.
#SBATCH --job-name=r13-furrow
#SBATCH --partition=cpu
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=58G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1; cd ~/wood-defect-seg; export PY=$(poetry env info -p)/bin/python LABELS=${L:-$HOME/rv15/after}
ls $LABELS | grep -o "DUB_[0-9]*" | sort -Vu | xargs -P 6 -I{} "$PY" ~/r13/furrow13.py ${O:-$HOME/r13/furrow} {}
echo "== done $(date)"
