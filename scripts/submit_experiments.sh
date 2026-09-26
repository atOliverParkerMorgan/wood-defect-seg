#!/bin/bash
# Slurm ARRAY job: one array task per experiment listed in experiments/experiments.txt.
#
# Usage (from the repo root):
#   sbatch scripts/submit_experiments.sh                 # all experiments, fold 0
#   FOLD=0 sbatch scripts/submit_experiments.sh          # explicit fold
#   sbatch --gres=gpu:a100_80:1 scripts/submit_experiments.sh   # override GPU type
#
# Each task trains one experiment into its own results folder
# (nnUNetTrainerWoodDefect_<name>), so nothing collides. You have the cluster to
# yourself, so %N caps concurrent tasks — bump it if you want more at once.
#SBATCH --job-name=wood-exp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-8%4
#SBATCH --output=slurm_logs/%x_%A_%a.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

LIST=experiments/experiments.txt
mapfile -t EXPS < <(grep -vE '^\s*(#|$)' "$LIST")
EXP="${EXPS[$SLURM_ARRAY_TASK_ID]}"

echo "== array task $SLURM_ARRAY_TASK_ID -> experiment '$EXP' on $(hostname) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_n_proc_DA="${SLURM_CPUS_PER_TASK:-8}"
export nnUNet_compile=0

poetry run wood-seg train --fold "${FOLD:-0}" --experiment "$EXP" --device cuda
echo "== done: $EXP =="
