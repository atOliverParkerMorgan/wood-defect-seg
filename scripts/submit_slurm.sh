#!/bin/bash
# Slurm submission script for wood-seg training on the FIT cluster (cf-frontend01/02).
#
# Usage:
#   sbatch scripts/submit_slurm.sh                 # trains fold 0
#   FOLD=1 sbatch scripts/submit_slurm.sh          # trains fold 1
#
# GPU types available via --gres (pick one): p100_16, v100_32, a100_40, a100_80
# Partitions: gpu (up to 7 days), vip (24 h, needs approval), gpu2 (15 min, teaching)
#SBATCH --job-name=wood-seg-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%j.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
mkdir -p slurm_logs

# Point workers at the data / config (adjust to your paths).
export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"

poetry run wood-seg train --fold "${FOLD:-0}" --device cuda
