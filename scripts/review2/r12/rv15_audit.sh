#!/bin/bash
# Round 12 audit (2026-12-17): audit.py (slice steps + rim strips) per log, a node per task.
#   sbatch --array=0-30%10 rv15_audit.sh       (LABELS_DIR: optional dir with CASE.nii.gz to audit instead of the build)
#SBATCH --job-name=rv15-aud
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%A_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$SLURM_ARRAY_TASK_ID])")
L="${LABELS_DIR:-}/$case.nii.gz"
[ -n "${LABELS_DIR:-}" ] && [ -f "$L" ] && export LABELS="$L"
echo "== $case ${LABELS:-build} $(date)"
MPLBACKEND=Agg OMP_NUM_THREADS=4 "$PY" ~/rv15/r12/audit.py "$case" ~/rv15/audit
echo "== done $case $(date)"
