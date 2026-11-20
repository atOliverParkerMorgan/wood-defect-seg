#!/bin/bash
# The 31 logs with the review-fixes code: on the logs with insect from the crack codes, rerun the crack step first
# (back up crack/ once), mark it applied; then rebuild the final labels and diff against the 2026-10-13 labels.
#SBATCH --job-name=rv-all
#SBATCH --partition=cpu
#SBATCH --time=08:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review/src
i=$SLURM_ARRAY_TASK_ID
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$i])")
if [[ " DUB_14 DUB_16 DUB_17 DUB_18 DUB_20 DUB_22 DUB_23 DUB_36 DUB_40 " == *" $case "* ]]; then
  mkdir -p ~/review_fix/crack_before
  [ -d ~/review_fix/crack_before/$case ] || cp -a data/annotation/cases/$case/crack ~/review_fix/crack_before/$case
  poetry run wood-seg annotate crack --index "$i"
  poetry run wood-seg annotate crack-apply --index "$i" --no-rebuild
fi
poetry run python ~/review_fix/rv_apply.py "$i"
echo "== rv all $case done"
