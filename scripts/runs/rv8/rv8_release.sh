#!/bin/bash
# Release 2026-11-18 (review 2, round 6). Usage: sbatch rv8_release.sh <sha of review-2>. One exclusive cpu node.
#SBATCH --job-name=rv8-release
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
OUT=data/release/final_labels_2026-11-18
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/rv8/code/src FINAL_RUN_HOME=$HOME/rv8 GOLD_FINAL=data/raw/labels_final_v8 GOLD_REPORT=data/annotation/final_gold_v8 RELEASE_README=RELEASE_README_2026-11-18.md
rm -rf "$OUT"
$(poetry env info -p)/bin/python ~/rv8/run/build_release.py "$OUT" "$1"
[ -f ~/rv8/qa_summary.json ] && cp ~/rv8/qa_summary.json "$OUT"/provenance/qa_summary.json || true
cd "$OUT" && sha256sum -c SHA256SUMS --quiet && echo "checksums ok" && du -sh . && ls | head
