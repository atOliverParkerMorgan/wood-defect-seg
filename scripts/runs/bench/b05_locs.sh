#!/bin/bash
# The master nnU-Net samples foreground from a separate location store; nnUNetv2_preprocess_like_nnssl does not
# write it (b05 17828 / b05c 17829 died at the first batch: "contains neither a foreground sampling location store").
# 17859 (cpu, 60G, -np 4) ran out of memory in 41 s: a whole log needs >12 GB per worker. amd: 300G, -np 6.
#SBATCH --job-name=b05-locs
#SBATCH --partition=amd
#SBATCH --cpus-per-task=12
#SBATCH --time=0-06:00:00
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/bench/logs/%x_%j.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
PL=$(ls $nnUNet_preprocessed/Dataset012_WoodBench/ | grep "^ptPlans__nnFoundationCNN" | sed "s/.json$//" | head -1)
echo "plans $PL $(date)"
~/venvs/nnunet-master/bin/nnUNetv2_extract_sampling_locations -d 12 -plans_name "$PL" -c 3d_fullres -np 6 --no_pbar
ls $nnUNet_preprocessed/Dataset012_WoodBench/Spacing__0.65_0.40_0.65___Norm__Z | grep -v "\.b2nd$\|\.pkl$" || true
echo "== done locs $(date)"
