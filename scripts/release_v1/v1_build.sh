#!/bin/bash
# Dataset v1.0 (docs/NEXT_PHASE.md, items 1-5) from a finished label release, on one exclusive cpu node:
# convention masks and table, log geometry, the blind point audit's sample and images, the package (+ Zenodo set).
#   REL=data/release/final_labels_2026-11-20 SHA=<commit> CODE=~/v1/code sbatch scripts/release_v1/v1_build.sh
# Copy metadata/acquisition.csv (scripts/release_v1/metadata.py dicom, from the scans' zips) to $OUT first.
#SBATCH --job-name=v1-build
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=10:00:00
#SBATCH --mem=60G
#SBATCH --cpus-per-task=16
#SBATCH --output=/home/morgaoli/v1/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/v1/code}
REL=${REL:-data/release/final_labels_2026-11-20}
OUT=${OUT:-$HOME/v1}
VERSION=${VERSION:-1.0.0-rc1}
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$CODE/src
PY=$(poetry env info -p)/bin/python
R=$CODE/scripts/release_v1
[ -d "$REL/logs" ] || { echo "no release at $REL"; exit 1; }
mkdir -p "$OUT/masks" "$OUT/logs"
LOGS=$(ls "$REL"/logs/*.nii.gz | xargs -n1 basename | sed 's/\.nii\.gz$//')
echo "== masks $(date)"
echo "$LOGS" | xargs -P 4 -I{} "$PY" "$R/conventions.py" mask {} "$REL/logs/{}.nii.gz" "$OUT/masks" > "$OUT/masks.jsonl" || exit 1
echo "== table $(date)"
"$PY" "$R/conventions.py" table "$OUT/conventions.csv" "$OUT/masks" "$REL/logs" || exit 1
echo "== geometry $(date)"
"$PY" "$R/metadata.py" geometry "$OUT/geometry.csv" "$REL"/logs/*.nii.gz > "$OUT/geometry.log" || exit 1
echo "== audit sample $(date)"
"$PY" "$R/audit_sample.py" "$OUT/audit" --logs-dir "$REL/logs" --gold-dir "$REL/gold" || exit 1
cp "$OUT/conventions.notes.json" "$OUT/audit/conventions.json"
echo "== package $(date)"
"$PY" "$R/package.py" "$OUT/oak-ct-defects-v$VERSION" --release "$REL" --version "$VERSION" --masks "$OUT/masks" \
  --conventions "$OUT/conventions.csv" --acquisition "$OUT/acquisition.csv" --geometry "$OUT/geometry.csv" \
  ${GOLD_DIR:+--gold-dir "$GOLD_DIR"} --code-commit "${SHA:-}" --zenodo || exit 1
echo "== done $(date)"
