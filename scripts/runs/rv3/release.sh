#!/bin/bash
#SBATCH --job-name=rv3-release
#SBATCH --partition=amd
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/home/morgaoli/rv3/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/wood-defect-seg-review2/src FINAL_RUN_HOME=$HOME/rv3 GOLD_FINAL=data/raw/labels_final_v4 GOLD_REPORT=data/annotation/final_gold_v4 RELEASE_README=RELEASE_README_2026-10-27.md
rm -rf data/release/final_labels_2026-10-27
$(poetry env info -p)/bin/python ~/rv3/run/build_release.py data/release/final_labels_2026-10-27 "$1"
[ -f ~/rv3/qa_summary.json ] && cp ~/rv3/qa_summary.json data/release/final_labels_2026-10-27/provenance/qa_summary.json || true
cd data/release/final_labels_2026-10-27 && sha256sum -c SHA256SUMS --quiet && echo "checksums ok" && du -sh .
