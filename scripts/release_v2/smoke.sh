#!/bin/bash
# Smoke: ~20 min of one trainer, to measure epoch time and memory. MODE=pre (nnUNetv2_train_pretrained) or scratch (nnUNetv2_train).
#SBATCH --job-name=v2-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
set -uo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=/home/morgaoli/v2/smoke_results/$SLURM_JOB_ID
export nnUNet_n_proc_DA=10 OMP_NUM_THREADS=8 nnUNet_compile=f
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== $MODE $TR $PL $(date)"
if [ "$MODE" = pre ]; then
  timeout 1200 ~/venvs/nnunet-master/bin/nnUNetv2_train_pretrained 16 3d_fullres 5 -tr "$TR" -p "$PL" &
else
  timeout 1200 ~/venvs/nnunet-master/bin/nnUNetv2_train 16 3d_fullres 5 -tr "$TR" -p "$PL" &
fi
P=$!
for i in $(seq 1 19); do sleep 60; nvidia-smi --query-gpu=memory.used --format=csv,noheader; done
wait $P
find $nnUNet_results -name "training_log*.txt" -exec tail -n 40 {} \;
