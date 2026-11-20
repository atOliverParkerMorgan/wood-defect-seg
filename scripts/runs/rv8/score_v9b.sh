#!/bin/bash
#SBATCH --job-name=score-v9b
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=0-03:00:00
#SBATCH --mem=56G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
ENV=$(poetry env info -p); export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/bench/code_50c4d09/src OMP_NUM_THREADS=1
R=data/nnUNet_results; O=results/bench/v9b_dry; mkdir -p $O
sc(){ n=$1; shift; t=$(mktemp -d); for d in "$@"; do for f in $d/validation/*.nii.gz; do ln -sf $PWD/$f $t/; done; done; wood-seg bench-eval --pred-dir $t --gold-dir $HOME/rv8/labels_final_v9b_dry --out $O/$n.json --workers 6 >/dev/null && echo "scored $n $(ls $t | wc -l)"; rm -rf $t; }
sc d12_b05_pretrained_official $R/Dataset012_WoodBench/PretrainedTrainer_300ep__ptPlans__*/fold_5
sc d2_e02_baseline $R/Dataset002_WoodDefects/nnUNetTrainerWoodDefect_e02_baseline__nnUNetResEncUNetLPlans__3d_fullres/fold_[0-4]
sc d11_e02_baseline $R/Dataset011_WoodDefects/nnUNetTrainerWoodDefect_e02_baseline__nnUNetResEncUNetLPlans__3d_fullres/fold_3[1-5]
echo "== done $(date)"
