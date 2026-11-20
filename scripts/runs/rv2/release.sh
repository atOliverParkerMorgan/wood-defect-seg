#!/bin/bash
#SBATCH --job-name=rv2-release
#SBATCH --partition=amd
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/home/morgaoli/rv2/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/wood-defect-seg-review2/src FINAL_RUN_HOME=$HOME/rv2 GOLD_FINAL=data/raw/labels_final_v3 GOLD_REPORT=data/annotation/final_gold_v3 RELEASE_README=RELEASE_README_2026-10-26.md
rm -rf data/release/final_labels_2026-10-26
$(poetry env info -p)/bin/python ~/rv2/run/build_release.py data/release/final_labels_2026-10-26 d426d11
[ -f ~/rv2/qa_summary.json ] && cp ~/rv2/qa_summary.json data/release/final_labels_2026-10-26/provenance/qa_summary.json || true
cd data/release/final_labels_2026-10-26 && sha256sum -c SHA256SUMS --quiet && echo "checksums ok" && du -sh .
