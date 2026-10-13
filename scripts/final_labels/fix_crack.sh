#!/bin/bash
# Step 5 fix: one log whose crack relabels the redraw dropped (26c2bf6): back up crack/, rerun `annotate crack`
# (starts from the labels before the redraw), rebuild the final labels, then QA, enclosed background and the
# human-decision diff again. Array over the log indices.
#SBATCH --job-name=fr-fixcrack
#SBATCH --partition=cpu
#SBATCH --time=03:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/final_run/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg
unset PYTHONPATH
i=$SLURM_ARRAY_TASK_ID
case=$(ls data/annotation/cases | sort | sed -n "$((i + 1))p")
mkdir -p ~/final_run/crack_before
[ -d ~/final_run/crack_before/$case ] || cp -a data/annotation/cases/$case/crack ~/final_run/crack_before/$case
poetry run wood-seg annotate crack --index "$i"
poetry run python ~/final_run/final_apply.py "$i"
poetry run python ~/final_run/qa_log.py log "$i"
poetry run python ~/final_run/interior_bg.py log "$i"
poetry run python ~/final_run/human_diff.py "$case"
echo "== fix crack $case done"
