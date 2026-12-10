#!/bin/bash
# Smoke test of a benchmark trainer: 2 epochs on Dataset011 fold 31 (dub_1 held out), code from the bench worktree.
#SBATCH --job-name=bench-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
ENV=$(poetry env info -p)
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/wood-defect-seg-bench/src
export OMP_NUM_THREADS=8 nnUNet_n_proc_DA=8 nnUNet_compile=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "== smoke $EXP"
wood-seg train --experiment "$EXP" --dataset-id 11 --fold 31 --device cuda
echo "== done $EXP"
