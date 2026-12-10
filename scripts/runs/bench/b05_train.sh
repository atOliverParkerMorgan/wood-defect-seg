#!/bin/bash
# b05: ResEnc-L from nnFoundationCNN (MAE on 2.1M CT/MR/PET volumes, DKFZ 2026), fine-tuned on Dataset012 fold 5
# (the 31 logs; validation = the 21 gold parts). TR=PretrainedTrainer_300ep (fine-tune) or, with SCRATCH=1,
# TR=PretrainedTrainer --from_scratch (b05c: the same network, plans and loss from random init, 1000 epochs).
#SBATCH --job-name=b05-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/bench/logs/%x_%j.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
export nnUNet_n_proc_DA=10 OMP_NUM_THREADS=8 nnUNet_compile=f
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
PL=$(ls $nnUNet_preprocessed/Dataset012_WoodBench/ | grep "^ptPlans__nnFoundationCNN" | sed "s/.json$//" | head -1)
echo "plans $PL"
EXTRA=""; [ "${SCRATCH:-0}" = 1 ] && EXTRA="--from_scratch"
~/venvs/nnunet-master/bin/nnUNetv2_train_pretrained 12 3d_fullres 5 -tr ${TR:-PretrainedTrainer_300ep} -p "$PL" $EXTRA ${CONT:-}
echo "== done b05 TR=${TR:-PretrainedTrainer_300ep} scratch=${SCRATCH:-0} $(date)"
