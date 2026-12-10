#!/bin/bash
#SBATCH --job-name=rv6-polar
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/morgaoli/rv6/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 PYTHONPATH=$HOME/wood-defect-seg-review2/src
PY=$(poetry env info -p)/bin/python
ZS=62,97,132,166,201,236,271,305,340,375,410,444,479,514,549,584,618,653,688,723,757,792,827,862,897,931,966,1001,1036,1070,1105,1140,1175,1209,1244,1279
"$PY" ~/rv6/run/d4_polar.py ~/rv6/polar DUB_4 data/release/final_labels_2026-10-29/logs data/annotation/human_review2/pins_2026-11-08.json $ZS
"$PY" ~/rv6/run/d4_polar.py ~/rv6/polar DUB_2 data/release/final_labels_2026-10-29/logs data/annotation/human_review2/pins_2026-11-08.json
