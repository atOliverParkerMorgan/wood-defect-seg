#!/bin/bash
# The render service (docs/REVIEW_KIT.md): one small CPU job holding a few logs in memory.
#SBATCH --job-name=rq-serve
#SBATCH --partition=gpu
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --exclude=cf-prod-node-038
#SBATCH --output=/home/morgaoli/val/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/val/code_saw/src
PY=$(poetry env info -p)/bin/python
exec "$PY" ~/val/code_saw/scripts/review_kit/serve.py ~/val/rq ${HOURS:-47}
