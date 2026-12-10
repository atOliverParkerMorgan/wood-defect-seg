#!/bin/bash
# Release 2026-10-29 (review 2, round 3). Usage: sbatch release.sh <sha of review-2>. cpu, not amd (the amd node was taken).
#SBATCH --job-name=rv4-release
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
OUT=data/release/final_labels_2026-10-29
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/wood-defect-seg-review2/src FINAL_RUN_HOME=$HOME/rv4 GOLD_FINAL=data/raw/labels_final_v5 GOLD_REPORT=data/annotation/final_gold_v5 RELEASE_README=RELEASE_README_2026-10-29.md
rm -rf "$OUT"
$(poetry env info -p)/bin/python ~/rv4/run/build_release.py "$OUT" "$1"
[ -f ~/rv4/qa_summary.json ] && cp ~/rv4/qa_summary.json "$OUT"/provenance/qa_summary.json || true
cd "$OUT" && sha256sum -c SHA256SUMS --quiet && echo "checksums ok" && du -sh .
