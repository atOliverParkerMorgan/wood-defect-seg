#!/bin/bash
# b05/b05c: Dataset012 preprocessed like the nnFoundationCNN pretraining (nnU-Net master: z-score input, the dataset own
# spacing kept ("default_nnunet"), patch 192^3 = 125 x 77 x 125 mm). Needs Dataset012 planned (nnUNetResEncUNetLPlans).
#SBATCH --job-name=b05-prep
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/bench/logs/%x_%j.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
~/venvs/nnunet-master/bin/nnUNetv2_preprocess_like_nnssl -d 12 -n nnFoundationCNN \
  -pc /home/morgaoli/nnssl_models/MIC-DKFZ_nnFoundationCNN/checkpoint_final.pth -am default_nnunet -np ${NP:-2}
ls $nnUNet_preprocessed/Dataset012_WoodBench/
echo "== b05 prep done $(date)"
