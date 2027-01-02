#!/bin/bash
# Dataset v1.0: refresh the package's documents (baselines, audit) without touching the volumes or the archives.
#   REL=data/release/final_labels_<date> BEN=data/release/final_labels_2026-12-02 SHA=<commit> VERSION=1.0.0 AUDIT=~/v1/audit.md CODE=~/v1/code \
#     [DOI=10.5281/zenodo.N DATE=YYYY-MM-DD] [FINAL_DIR=results/bench/phase1/Dataset016_WoodFinal_2026-12-02] sbatch --dependency=afterany:<scoring job> scripts/release_v1/v1_docs.sh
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
OUT=${OUT:-$HOME/v1}
: "${REL:?set REL=data/release/final_labels_<date>}" "${BEN:?set BEN=data/release/final_labels_<date>}" "${SHA:?set SHA=<code commit>}" "${VERSION:?set VERSION=1.0.0}"
export PYTHONPATH=$CODE/src
PY=$(poetry env info -p)/bin/python
R=$CODE/scripts/release_v1
"$PY" "$R/baselines.py" results/bench/${GOLD_TAG:-v10} results/bench/hand_v1 "$OUT/baselines.md" ${FINAL_DIR:-} > /dev/null || exit 1
"$PY" "$R/package.py" "$OUT/oak-ct-defects-v$VERSION" --release "$REL" --benchmark-release "$BEN" --version "$VERSION" --masks "$OUT/masks" \
  --conventions "$OUT/conventions.csv" --acquisition "$OUT/acquisition.csv" --geometry "$OUT/geometry.csv" \
  --test-geometry "$OUT/geometry_test.csv" --overview "$OUT/fig/overview.jpg" ${CHANGES:+--changes "$CHANGES"} \
  ${GOLD_DIR:+--gold-dir "$GOLD_DIR"} --code-commit "$SHA" ${DOI:+--doi "$DOI"} ${DATE:+--date "$DATE"} --baselines "$OUT/baselines.md" ${AUDIT:+--audit "$AUDIT"} $([ -n "${FULL:-}" ] || echo --docs-only) ${ZENODO:+--zenodo} || exit 1
"$PY" "$R/check_package.py" "$OUT/oak-ct-defects-v$VERSION" || echo "== check_package found problems (above)"
echo "== done $(date)"
