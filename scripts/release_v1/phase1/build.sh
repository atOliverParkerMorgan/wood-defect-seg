#!/bin/bash
# Phase 1 (docs/NEXT_PHASE.md 1.4-1.6): one training dataset = the 21 gold parts + the 31 logs of RELEASE, prepared
# like Dataset012 but preprocessed only the nnFoundationCNN way (the pretrained 300-epoch recipe), then the folds of
# splits.py: "bench" (0-4 leave a gold log out, 5 official, 6 official without dub_1's stem-mates) on DID, and, with
# ALIAS_DID, the alias dataset with "cvscale" (0-4 CV grouped by stem, 5-9 scaling); see splits.py.
#   CODE=~/v1/code_<sha> DID=16 DNAME=WoodFinal RELEASE=data/release/final_labels_2026-12-02 ALIAS_DID=17 \
#     sbatch scripts/release_v1/phase1/build.sh
# CODE (a versioned `git archive` copy of the repo: never replace it while jobs use it), DID, DNAME and RELEASE are
# required; GOLD defaults to the current gold of configs/versions.json. Needs about 15 GB (raw) + 46 GB (preprocessed)
# of the 500 GB home quota. Writes $nnUNet_raw/<NAME>/provenance.json (code, release, gold, nnU-Net version).
#SBATCH --job-name=p1-build
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --mem=60G
#SBATCH --cpus-per-task=16
#SBATCH --output=/home/morgaoli/v1/logs/%x_%j.log
set -euo pipefail
: "${CODE:?set CODE=~/v1/code_<sha>}" "${DID:?set DID}" "${DNAME:?set DNAME}" "${RELEASE:?set RELEASE=data/release/final_labels_<date>}"
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
ENV=$(poetry env info -p)
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$CODE/src
D=$PWD/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
[ -d "$CODE/src" ] || { echo "no code at $CODE"; exit 1; }
GOLD=${GOLD:-$(python -m wood_seg.versions gold-dir)}
[ -d "$GOLD" ] || { echo "no gold folder $GOLD"; exit 1; }
[ -d "$RELEASE/logs" ] || { echo "no release at $RELEASE"; exit 1; }
[ "$(ls "$GOLD"/*.nii.gz | wc -l)" = 21 ] || { echo "$GOLD does not hold 21 gold parts"; exit 1; }
[ "$(ls "$RELEASE"/logs/*.nii.gz | wc -l)" = 31 ] || { echo "$RELEASE/logs does not hold 31 logs"; exit 1; }
NAME=$(printf "Dataset%03d_%s" "$DID" "$DNAME")
for other in "$nnUNet_raw"/$(printf "Dataset%03d_" "$DID")* "$nnUNet_preprocessed"/$(printf "Dataset%03d_" "$DID")*; do
  if [ -e "$other" ] && [ "$(basename "$other")" != "$NAME" ]; then echo "dataset id $DID is taken by $other"; exit 1; fi
done
used_gb=$(( $(du -sk ~ | cut -f1) / 1024 / 1024 ))
[ $((500 - used_gb)) -ge 70 ] || { echo "~${used_gb} GB of the 500 GB quota used; the dataset needs ~61 GB more"; exit 1; }
L=data/bench_labels_$DID
rm -rf "$L" && mkdir -p "$L/gold" "$L/logs"
for f in "$GOLD"/*.nii.gz; do ln -s "$PWD/$f" "$L/gold/"; done
for f in "$RELEASE"/logs/*.nii.gz; do ln -s "$PWD/$f" "$L/logs/"; done
echo "== $NAME: gold $(ls $L/gold | wc -l) from $GOLD, logs $(ls $L/logs | wc -l) from $RELEASE $(date)"
rm -rf "$nnUNet_raw/$NAME" "$nnUNet_preprocessed/$NAME"
wood-seg prepare --images data/raw/images --images data/pseudo/images --labels "$L/gold" --labels "$L/logs" \
  --dataset-id "$DID" --dataset-name "$DNAME"
python - "$nnUNet_raw/$NAME/provenance.json" "$CODE" "$RELEASE" "$GOLD" <<'EOF'
import datetime, json, subprocess, sys
from wood_seg import versions
out, code, release, gold = sys.argv[1:]
freeze = subprocess.run([f"{__import__('os').path.expanduser('~')}/venvs/nnunet-master/bin/pip", "freeze"],
                        capture_output=True, text=True).stdout
json.dump({"code": code, "code_version": versions.code_version(), "release": release, "gold": gold,
           "nnunet": [l for l in freeze.splitlines() if "nnunet" in l.lower()],
           "built": datetime.datetime.now().isoformat(timespec="seconds")}, open(out, "w"), indent=1)
EOF
cat "$nnUNet_raw/$NAME/provenance.json"
echo "== fingerprint $(date)"
nnUNetv2_extract_fingerprint -d "$DID" -np "${NP:-2}"
nnUNetv2_move_plans_between_datasets -s 12 -t "$DID" -sp nnUNetResEncUNetLPlans -tp nnUNetResEncUNetLPlans
cp "$nnUNet_raw/$NAME/dataset.json" "$nnUNet_preprocessed/$NAME/dataset.json"
cp "$nnUNet_raw/$NAME/provenance.json" "$nnUNet_preprocessed/$NAME/provenance.json"
echo "== preprocess like nnssl $(date)"
~/venvs/nnunet-master/bin/nnUNetv2_preprocess_like_nnssl -d "$DID" -n nnFoundationCNN \
  -pc /home/morgaoli/nnssl_models/MIC-DKFZ_nnFoundationCNN/checkpoint_final.pth -am default_nnunet -np "${NP:-2}"
python "$CODE/scripts/release_v1/phase1/splits.py" "$nnUNet_raw/$NAME" "$nnUNet_preprocessed/$NAME/splits_final.json" --layout bench
if [ -n "${ALIAS_DID:-}" ]; then
  bash "$CODE/scripts/release_v1/phase1/alias.sh" "$DID" "$ALIAS_DID" "${DNAME}CV" "$CODE"
fi
echo "== done $NAME $(date)"
