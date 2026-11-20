#!/bin/bash
#SBATCH --job-name=gold-crops
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=0-01:00:00
#SBATCH --mem=32G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
P=data/nnUNet_results/Dataset012_WoodBench/PretrainedTrainer_300ep__ptPlans__nnFoundationCNN____Spacing__0.65_0.40_0.65___Norm__Z__3d_fullres/fold_5/validation
PYTHONPATH=$HOME/rv8/code/src $PY ~/rv8/run/gold_crops.py $P ~/rv8/crops/${OUT:-gold_bark}.npz "$@"
echo "== done $(date)"
