#!/bin/bash
# Phase 1: the foreground sampling locations nnU-Net master needs, for each DIDS dataset, in ONE amd job (a whole log
# needs > 12 GB per worker; never two of the user's jobs on the amd node).   DIDS="13 14" sbatch locs.sh
#SBATCH --job-name=p1-locs
#SBATCH --partition=amd
#SBATCH --cpus-per-task=12
#SBATCH --time=0-06:00:00
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/v1/logs/%x_%j.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
for DID in $DIDS; do
  NAME=$(cd $nnUNet_preprocessed && ls -d $(printf "Dataset%03d_*" "$DID") | head -1)
  PL=$(ls $nnUNet_preprocessed/$NAME/ | grep "^ptPlans__nnFoundationCNN" | sed "s/.json$//" | head -1)
  echo "== $NAME $PL $(date)"
  ~/venvs/nnunet-master/bin/nnUNetv2_extract_sampling_locations -d "$DID" -plans_name "$PL" -c 3d_fullres -np 6 --no_pbar
done
echo "== done $(date)"
