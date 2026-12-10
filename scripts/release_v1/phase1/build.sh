#!/bin/bash
# Phase 1 (docs/NEXT_PHASE.md 1.4-1.6): one training dataset = the 21 gold parts + the 31 logs of RELEASE, prepared
# like Dataset012 but preprocessed only the nnFoundationCNN way (no nnUNetPlans preprocessing: the arms here all use
# the pretrained 300-epoch recipe), then the folds of splits.py.
#   DID=13 DNAME=WoodV1 RELEASE=data/release/final_labels_2026-11-20 sbatch build.sh
#   DID=14 DNAME=WoodV1Old RELEASE=data/release/final_labels_2026-10-13 sbatch build.sh
#SBATCH --job-name=p1-build
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --mem=60G
#SBATCH --cpus-per-task=16
#SBATCH --output=/home/morgaoli/v1/logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
ENV=$(poetry env info -p)
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=${CODE:-$HOME/v1/code}/src
D=$PWD/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
GOLD=${GOLD:-data/raw/labels_final_v9}
NAME=$(printf "Dataset%03d_%s" "$DID" "$DNAME")
L=data/bench_labels_$DID
rm -rf "$L" && mkdir -p "$L/gold" "$L/logs"
for f in "$GOLD"/*.nii.gz; do ln -s "$PWD/$f" "$L/gold/"; done
for f in "$RELEASE"/logs/*.nii.gz; do ln -s "$PWD/$f" "$L/logs/"; done
echo "== $NAME: gold $(ls $L/gold | wc -l), logs $(ls $L/logs | wc -l) from $RELEASE $(date)"
rm -rf "$nnUNet_raw/$NAME" "$nnUNet_preprocessed/$NAME"
wood-seg prepare --images data/raw/images --images data/pseudo/images --labels "$L/gold" --labels "$L/logs" \
  --dataset-id "$DID" --dataset-name "$DNAME"
echo "== fingerprint $(date)"
nnUNetv2_extract_fingerprint -d "$DID" -np "${NP:-2}"
nnUNetv2_move_plans_between_datasets -s 12 -t "$DID" -sp nnUNetResEncUNetLPlans -tp nnUNetResEncUNetLPlans
cp "$nnUNet_raw/$NAME/dataset.json" "$nnUNet_preprocessed/$NAME/dataset.json"
echo "== preprocess like nnssl $(date)"
~/venvs/nnunet-master/bin/nnUNetv2_preprocess_like_nnssl -d "$DID" -n nnFoundationCNN \
  -pc /home/morgaoli/nnssl_models/MIC-DKFZ_nnFoundationCNN/checkpoint_final.pth -am default_nnunet -np "${NP:-2}"
python "${CODE:-$HOME/v1/code}/scripts/release_v1/phase1/splits.py" "$nnUNet_raw/$NAME" "$nnUNet_preprocessed/$NAME/splits_final.json"
echo "== done $NAME $(date)"
