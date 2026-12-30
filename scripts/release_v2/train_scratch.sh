#!/bin/bash
# v2: a from-scratch nnU-Net trainer (nnUNetv2_train, nnU-Net master) on the nnFoundationCNN plan (192^3, z-score).
#   DID=18 FOLD=5 TR=nnUNet_PrimusV3S_Trainer sbatch train_scratch.sh       (PrimusV3-S: ~191 s/epoch on A100, 1000 epochs)
#   RES=~/v2/replica: a second run into another results root; CONT=--c resumes
#SBATCH --job-name=v2-scratch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --exclude=cf-prod-node-021,cf-prod-node-022,cf-prod-node-023,cf-prod-node-024,cf-prod-node-025,cf-prod-node-026,cf-prod-node-038
#SBATCH --time=5-00:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=${RES:-$D/nnUNet_results}
export nnUNet_n_proc_DA=10 OMP_NUM_THREADS=8 nnUNet_compile=f
NAME=$(cd $nnUNet_preprocessed && ls -d $(printf "Dataset%03d_*" "$DID") | head -1)
PL=$(ls $nnUNet_preprocessed/$NAME/ | grep "^ptPlans__nnFoundationCNN__" | sed "s/.json$//" | head -1)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "== $NAME fold $FOLD $PL $TR $(date)"
~/venvs/nnunet-master/bin/nnUNetv2_train "$DID" 3d_fullres "$FOLD" -tr "$TR" -p "$PL" ${CONT:-}
echo "== done $(date)"
