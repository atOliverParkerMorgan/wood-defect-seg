#!/bin/bash
# CPU Slurm job: flatten nested folder structure in unlabeled .zip files
# into data/raw/unlabeled/ for use with wood-seg pseudo-label
#
# Usage (from repo root):
#   sbatch scripts/flatten_unlabeled.sh
#SBATCH --job-name=flatten-unlabeled
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x_%j.log

set -uo pipefail   # NOT -e: one bad zip must not kill the whole job
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs data/raw/unlabeled

echo "== flattening unlabeled data on $(hostname) =="

# Absolute paths — the previous version broke once the script cd'd into
# data/unlabeled, since "../$TARGET_DIR" then resolved to data/data/raw/unlabeled.
UNLABELED_ZIP_DIR="$PWD/data/unlabeled"
TARGET_DIR="$PWD/data/raw/unlabeled"

if [ ! -d "$UNLABELED_ZIP_DIR" ]; then
    echo "ERROR: $UNLABELED_ZIP_DIR not found"
    exit 1
fi

ZIP_COUNT=$(ls "$UNLABELED_ZIP_DIR"/*.zip 2>/dev/null | wc -l)
echo "Found $ZIP_COUNT .zip files to extract"

OK=0
FAILED=()

cd "$UNLABELED_ZIP_DIR"
for zip in *.zip; do
    stem="${zip%.zip}"
    if [ -f "$TARGET_DIR/${stem}_0000.nii.gz" ] || [ -f "$TARGET_DIR/${stem}.zip" ]; then
        echo "Skipping $zip (already extracted)"
        OK=$((OK + 1))
        continue
    fi
    echo "Processing $zip..."
    tmp="temp_extract_$$_$RANDOM"
    if ! unzip -q "$zip" -d "$tmp" 2>&1; then
        echo "WARNING: $zip failed to extract (corrupt or multi-part archive) — skipping"
        FAILED+=("$zip")
        rm -rf "$tmp"
        continue
    fi
    find "$tmp" -type f \( -name "*.nii.gz" -o -name "*.nii" \) -exec cp {} "$TARGET_DIR/" \;
    find "$tmp" -type f -name "*.zip" -exec cp {} "$TARGET_DIR/" \;
    rm -rf "$tmp"
    OK=$((OK + 1))
done
cd - > /dev/null

FINAL_COUNT=$(ls -1 "$TARGET_DIR" 2>/dev/null | wc -l)
echo "== flatten done: $OK/$ZIP_COUNT zips extracted, $FINAL_COUNT files in $TARGET_DIR =="
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "== FAILED (skipped, check these manually): ${FAILED[*]} =="
fi
ls -lh "$TARGET_DIR" | head -20
