#!/bin/bash
# Phase 1: the pretrained 300-epoch recipe (b05: nnFoundationCNN fine-tune, 192^3 patch, z-score) on one fold.
# RUNS="13:5 13:6 ..." (dataset:fold), one per array task:   RUNS="..." sbatch --array=0-11%4 train.sh
#SBATCH --job-name=p1-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --exclusive
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/v1/logs/%x_%A_%a.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
export nnUNet_n_proc_DA=10 OMP_NUM_THREADS=8 nnUNet_compile=f
RUN=$(echo $RUNS | tr " " "\n" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
DID=${RUN%%:*}; FOLD=${RUN##*:}
NAME=$(cd $nnUNet_preprocessed && ls -d $(printf "Dataset%03d_*" "$DID") | head -1)
PL=$(ls $nnUNet_preprocessed/$NAME/ | grep "^ptPlans__nnFoundationCNN" | sed "s/.json$//" | head -1)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "== $NAME fold $FOLD $PL $(date)"
~/venvs/nnunet-master/bin/nnUNetv2_train_pretrained "$DID" 3d_fullres "$FOLD" -tr ${TR:-PretrainedTrainer_300ep} -p "$PL" ${CONT:-}
echo "== done $NAME fold $FOLD $(date)"
