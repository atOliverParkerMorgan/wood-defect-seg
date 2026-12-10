#!/bin/bash
#SBATCH --job-name=rv4-mouth
#SBATCH --partition=serial
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg-review2
PY=$(cd ~/wood-defect-seg && poetry env info -p)/bin/python
export PYTHONPATH=$PWD/src
cd ~/wood-defect-seg
"$PY" ~/rv4/run/mouth_diag.py DUB_16 1280 44,278 46,278 48,278 50,278 53,277
"$PY" ~/rv4/run/mouth_diag.py DUB_16 1399 48,283 50,283 52,283 54,283 58,283
"$PY" ~/rv4/run/mouth_diag.py DUB_4 862 187,74 186,71 186,69 185,67 185,66
"$PY" ~/rv4/run/mouth_diag.py DUB_4 757 410,190 412,190 414,190
