#!/bin/bash
# Plans for the pretrained Primus-M (OpenMind MAE) on DID, keeping the dataset spacing (shares the nnFoundationCNN data folder).
#SBATCH --job-name=v2-plan-primus
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
~/venvs/nnunet-master/bin/nnUNetv2_preprocess_like_nnssl -d "$DID" -n PrimusM_OpenMind_MAE \
  -pc /home/morgaoli/nnssl_models/MIC-DKFZ_PrimusM-OpenMind-MAE/checkpoint_final.pth -am default_nnunet -np 2
ls -la $nnUNet_preprocessed/$(cd $nnUNet_preprocessed && ls -d $(printf "Dataset%03d_*" $DID) | head -1)
