#!/bin/bash
#SBATCH --job-name=rv-layer
#SBATCH --partition=amd
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python
seq 0 30 | xargs -P 16 -I{} sh -c '"$PY" ~/review_fix/layer_check.py {}'
