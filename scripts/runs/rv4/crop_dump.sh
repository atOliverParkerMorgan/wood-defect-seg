#!/bin/bash
#SBATCH --job-name=rv4-crop
#SBATCH --partition=serial
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
rm -rf ~/rv4/crops4; mkdir -p ~/rv4/crops4
"$PY" ~/rv4/run/crop_dump.py ~/rv4/crops4 DUB_10 572 581 598
"$PY" ~/rv4/run/crop_dump.py ~/rv4/crops4 DUB_13 1532
"$PY" ~/rv4/run/crop_dump.py ~/rv4/crops4 DUB_16 1280 1399 1479
"$PY" ~/rv4/run/crop_dump.py ~/rv4/crops4 DUB_14 953 827
"$PY" ~/rv4/run/crop_dump.py ~/rv4/crops4 DUB_4 862 688
