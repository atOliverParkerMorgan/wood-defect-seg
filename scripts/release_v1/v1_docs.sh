#!/bin/bash
# Dataset v1.0: refresh the package's documents (baselines, audit) without touching the volumes or the archives.
#   AUDIT=~/v1/audit.md CODE=~/v1/code sbatch --dependency=afterany:<scoring job> scripts/release_v1/v1_docs.sh
#SBATCH --job-name=v1-docs
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --mem=30G
#SBATCH --output=/home/morgaoli/v1/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/v1/code}
REL=${REL:-data/release/final_labels_2026-11-20}
OUT=${OUT:-$HOME/v1}
VERSION=${VERSION:-1.0.0-rc1}
export PYTHONPATH=$CODE/src
PY=$(poetry env info -p)/bin/python
R=$CODE/scripts/release_v1
"$PY" "$R/baselines.py" results/bench/${GOLD_TAG:-v10} results/bench/hand_v1 "$OUT/baselines.md" > /dev/null || exit 1
"$PY" "$R/package.py" "$OUT/oak-ct-defects-v$VERSION" --release "$REL" --version "$VERSION" --masks "$OUT/masks" \
  --conventions "$OUT/conventions.csv" --acquisition "$OUT/acquisition.csv" --geometry "$OUT/geometry.csv" \
  ${GOLD_DIR:+--gold-dir "$GOLD_DIR"} --code-commit "${SHA:-d4ac6a7}" --baselines "$OUT/baselines.md" ${AUDIT:+--audit "$AUDIT"} $([ -n "${FULL:-}" ] || echo --docs-only) ${ZENODO:+--zenodo} || exit 1
echo "== done $(date)"
