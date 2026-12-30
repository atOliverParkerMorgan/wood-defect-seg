#!/bin/bash
#SBATCH --job-name=v2-reldiff12
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
cd ~/wood-defect-seg; export PATH="$HOME/.local/bin:$PATH"; ENV=$(poetry env info -p); "$ENV/bin/python" ~/v2/run/reldiff12.py
