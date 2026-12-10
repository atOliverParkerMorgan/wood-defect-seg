#!/bin/bash
# Audit of the 31 logs of a release (scripts/review2/audit_logs.py), 3 at a time on one exclusive cpu node.
#SBATCH --job-name=rv8-audit
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code/src
export PY=$(poetry env info -p)/bin/python REL=${REL:-data/release/final_labels_2026-11-14} OUT=${OUT:-$HOME/rv8/audit_1114}
ls $REL/logs/*.nii.gz | xargs -n1 basename | sed "s/.nii.gz//" | xargs -P 3 -I{} sh -c "\"\$PY\" ~/rv8/code/scripts/review2/audit_logs.py $REL/logs/{}.nii.gz {} $OUT > ~/rv8/logs/audit_{}.log 2>&1"
echo "all done $(date)"
