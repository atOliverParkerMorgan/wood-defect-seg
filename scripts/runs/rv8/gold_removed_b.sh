#!/bin/bash
#SBATCH --job-name=gold-rm
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=0-01:00:00
#SBATCH --mem=32G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
P=data/nnUNet_results/Dataset012_WoodBench/PretrainedTrainer_300ep__ptPlans__nnFoundationCNN____Spacing__0.65_0.40_0.65___Norm__Z__3d_fullres/fold_5/validation
PYTHONPATH=$HOME/rv8/code7/src $(poetry env info -p)/bin/python ~/rv8/run/gold_removed_crops.py $P data/raw/labels_final_v8 ~/rv8/labels_final_v9b_dry ~/rv8/crops/gold_removed_b.npz "$@"
echo "== done $(date)"
