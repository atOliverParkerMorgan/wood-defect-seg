#!/bin/bash
# Round 13 audit: six independent tasks, one per node, each running its logs side by side. sbatch audit13.sh
#SBATCH --job-name=r13-audit
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --array=0-5
#SBATCH --exclusive
#SBATCH --mem=58G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%A_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH" MPLBACKEND=Agg OMP_NUM_THREADS=1
cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python L=${L:-$HOME/rv15/after} O=${O:-$HOME/r13/audit}
one() { P=$(ls data/nnUNet_results/Dataset017*/Pre*/fold_[0-4]/validation/$1.nii.gz | head -1); LABELS=$L/$1.nii.gz PRED=$P "$PY" ~/r13/audit13.py $1 $O; }
export -f one
ls data/annotation/cases | grep DUB_ | sort -V | awk -v k=$SLURM_ARRAY_TASK_ID 'NR%6==k' | xargs -P ${W:-5} -I{} bash -c 'one {}'
echo "== done $(date)"
