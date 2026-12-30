#!/bin/bash
#SBATCH --job-name=v2-release
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
set -euo pipefail
cd ~/wood-defect-seg
PY=$(~/.local/bin/poetry env info -p)/bin/python
"$PY" ~/v2/run/make_release.py data/release/final_labels_${REL:-2026-12-18}
cd data/release/final_labels_${REL:-2026-12-18} && sha256sum -c SHA256SUMS --quiet && echo sums-ok
