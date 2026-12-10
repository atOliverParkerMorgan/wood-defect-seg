#!/bin/bash
#SBATCH --job-name=gold-bare
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=0-02:00:00
#SBATCH --mem=56G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
P=data/nnUNet_results/Dataset012_WoodBench/PretrainedTrainer_300ep__ptPlans__nnFoundationCNN____Spacing__0.65_0.40_0.65___Norm__Z__3d_fullres/fold_5/validation
ls data/raw/labels_final_v8/*.nii.gz | xargs -n1 basename | sed "s/.nii.gz//" | PYTHONPATH=$HOME/rv8/code/src xargs -P 4 -n 1 $PY ~/rv8/run/gold_bare.py $P > ~/rv8/gold_bare.jsonl
echo "== done $(date) $(wc -l < ~/rv8/gold_bare.jsonl)"
