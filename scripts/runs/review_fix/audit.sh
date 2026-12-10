#!/bin/bash
# The blind audit of the final labels: MODE=components|render (array over the 31 logs) or MODE=sample (one task).
#SBATCH --job-name=rv-audit
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --mem=24G
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export MPLBACKEND=Agg
PY=$(poetry env info -p)/bin/python
if [ "$MODE" = sample ]; then $PY ~/review_fix/audit.py sample; else $PY ~/review_fix/audit.py "$MODE" "$SLURM_ARRAY_TASK_ID"; fi
