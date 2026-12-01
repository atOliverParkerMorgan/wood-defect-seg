#!/bin/bash
# Release 2026-12-01 (review 2, round 9; gold v10 unchanged). Usage: sbatch rv12_release.sh <sha of review-2>.
#SBATCH --job-name=rv12-release
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv12/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
OUT=data/release/final_labels_2026-12-01
CODE=${CODE:-$HOME/rv12/code_c}
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$CODE/src FINAL_RUN_HOME=$HOME/rv12 GOLD_FINAL=data/raw/labels_final_v10 GOLD_REPORT=data/annotation/final_gold_v10 RELEASE_README=RELEASE_README_2026-12-01.md
rm -rf "$OUT"
mkdir -p ~/rv12/run && cp ~/rv10/run/build_release.py ~/rv12/run/ && cp $CODE/scripts/review2/RELEASE_README_2026-12-01.md ~/rv12/run/
$(poetry env info -p)/bin/python ~/rv12/run/build_release.py "$OUT" "$1"
[ -f ~/rv12/qa_summary.json ] && cp ~/rv12/qa_summary.json "$OUT"/provenance/qa_summary.json || true
cd "$OUT" && sha256sum -c SHA256SUMS --quiet && echo "checksums ok" && du -sh . && ls | head
