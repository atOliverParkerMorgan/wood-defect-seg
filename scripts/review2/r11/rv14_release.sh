#!/bin/bash
# Release 2026-12-13 (round 11, the final expert review; gold v10 unchanged). Usage: sbatch rv14_release.sh <sha of final-review>.
#SBATCH --job-name=rv14-release
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv14/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
OUT=data/release/final_labels_2026-12-13
CODE=${CODE:-$HOME/rv14/code}
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$CODE/src FINAL_RUN_HOME=$HOME/rv14 GOLD_FINAL=data/raw/labels_final_v10 GOLD_REPORT=data/annotation/final_gold_v10 RELEASE_README=RELEASE_README_2026-12-13.md
rm -rf "$OUT"
mkdir -p ~/rv14/run && cp ~/rv10/run/build_release.py ~/rv14/run/ && cp $CODE/scripts/review2/RELEASE_README_2026-12-13.md ~/rv14/run/
$(poetry env info -p)/bin/python ~/rv14/run/build_release.py "$OUT" "$1"
[ -f ~/rv14/qa_summary.json ] && cp ~/rv14/qa_summary.json "$OUT"/provenance/qa_summary.json || true
cd "$OUT" && sha256sum -c SHA256SUMS --quiet && echo "checksums ok" && du -sh . && ls | head
