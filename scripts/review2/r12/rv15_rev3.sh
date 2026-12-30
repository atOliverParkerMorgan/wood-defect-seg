#!/bin/bash
# Round 12 review pass 3: local ops (rev3_ops.json) on ~/rv15/after, one log per task. CASES env (space separated), array index -> case. Outputs ~/rv15/rev3/ops.
#SBATCH --job-name=rv15-rev3
#SBATCH --partition=cpu
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%A_%a.log
export PATH="$HOME/.local/bin:$PATH"; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python
read -ra C <<< "$CASES"; case=${C[$SLURM_ARRAY_TASK_ID]}
export LABELS=~/rv15/after/$case.nii.gz
has() { python3 -c "import json,sys; sys.exit(0 if any(r['case']=='$case' for r in json.load(open('$1'))) else 1)"; }
echo "== $case $(date)"
has ~/rv15/r12/rev3_ops.json && MPLBACKEND=Agg "$PY" ~/rv15/r12/local_fix.py "$case" ~/rv15/r12/rev3_ops.json ~/rv15/rev3/ops
echo "== done $case $(date)"
