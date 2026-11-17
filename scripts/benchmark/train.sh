#!/bin/bash
# One benchmark arm on Dataset012: EXP=b01_resenc_wood|b02_resenc_vanilla|b03_primus_v2m_wood|b04_primus_m_wood,
# array over folds: 0-4 leave one gold log out, 5 the official split (train the 31 logs, test the 21 gold parts).
#   EXP=b01_resenc_wood sbatch --array=5 scripts/benchmark/train.sh          # official split only
#   EXP=b01_resenc_wood sbatch --array=0-5%3 scripts/benchmark/train.sh      # all six
# 1000 epochs of ResEnc-L took ~62 h on an A100 40 GB (223 s/epoch); Primus is measured by the smoke test.
#SBATCH --job-name=bench-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=slurm_logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ENV=$(poetry env info -p)
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=${BENCH_CODE:-$PWD}/src
export OMP_NUM_THREADS=8 nnUNet_n_proc_DA=8 nnUNet_compile=0
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
wood-seg train --experiment "$EXP" --dataset-id 12 --fold "$SLURM_ARRAY_TASK_ID" --device cuda
echo "== done $EXP fold $SLURM_ARRAY_TASK_ID"
