#!/bin/bash
# GPU Slurm job: run the nnInteractive server so 3D Slicer (SlicerNNInteractive extension) on
# your laptop can do click-to-segment corrections. Connect with scripts/nninteractive_tunnel.sh.
#
# One-time setup (login node): a separate venv so the training env's pinned torch is untouched
#   python3 -m venv ~/venvs/nninteractive
#   ~/venvs/nninteractive/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
#   ~/venvs/nninteractive/bin/pip install nnInteractive
#
# Usage (from repo root):
#   sbatch scripts/submit_nninteractive_server.sh                 # 8 h session
#   sbatch --time=02:00:00 scripts/submit_nninteractive_server.sh
#SBATCH --job-name=nninteractive
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_40:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs

VENV="${NNINTERACTIVE_VENV:-$HOME/venvs/nninteractive}"
PORT="${PORT:-1527}"
KEY_FILE="$HOME/.config/wood-seg/nninteractive.key"
mkdir -p "$(dirname "$KEY_FILE")"
[ -s "$KEY_FILE" ] || { openssl rand -hex 32 > "$KEY_FILE"; chmod 600 "$KEY_FILE"; }

# The model was downloaded on the login node at install time; compute nodes may be offline.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "== nnInteractive server on $(hostname):$PORT =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
exec "$VENV/bin/nninteractive-server" --model "${MODEL:-nnInteractive_v1.0}" \
    --host 0.0.0.0 --port "$PORT" --api-key "$(cat "$KEY_FILE")"
