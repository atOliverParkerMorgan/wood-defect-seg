#!/bin/bash
#SBATCH --job-name=rv-release
#SBATCH --partition=cpu
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/wood-defect-seg-review/src FINAL_RUN_HOME=$HOME/review_fix GOLD_FINAL=data/raw/labels_final_v2 GOLD_REPORT=data/annotation/final_gold_v2 RELEASE_README=RELEASE_README_2026-10-19.md
rm -rf data/release/final_labels_2026-10-19
$(poetry env info -p)/bin/python ~/review_fix/build_release.py data/release/final_labels_2026-10-19 66ab464
cp ~/review_fix/qa_summary.json data/release/final_labels_2026-10-19/provenance/qa_summary.json
cd data/release/final_labels_2026-10-19 && sha256sum -c SHA256SUMS --quiet && echo "checksums ok"
