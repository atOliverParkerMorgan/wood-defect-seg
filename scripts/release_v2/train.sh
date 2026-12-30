#!/bin/bash
# v2 (2026-12-18): one pretrained fine-tune (nnUNetv2_train_pretrained, nnU-Net master) per array task.
# RES (results root, default data/nnUNet_results; a replica run goes to ~/v2/replica). RUNS="16:5 18:5" (dataset:fold), TR (trainer, default PretrainedTrainer_300ep), PLN (plans prefix: nnFoundationCNN or PrimusM_OpenMind_MAE)
#   RUNS="16:5" TR=PretrainedTrainer_Primusx_300ep PLN=PrimusM_OpenMind_MAE sbatch --array=0 train.sh
#SBATCH --job-name=v2-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --exclude=cf-prod-node-021,cf-prod-node-022,cf-prod-node-023,cf-prod-node-024,cf-prod-node-025,cf-prod-node-026,cf-prod-node-038
#SBATCH --time=3-00:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%A_%a.log
set -euo pipefail
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=${RES:-$D/nnUNet_results}
export nnUNet_n_proc_DA=10 OMP_NUM_THREADS=8 nnUNet_compile=f
RUN=$(echo $RUNS | tr " " "\n" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
DID=${RUN%%:*}; FOLD=${RUN##*:}
NAME=$(cd $nnUNet_preprocessed && ls -d $(printf "Dataset%03d_*" "$DID") | head -1)
PL=$(ls $nnUNet_preprocessed/$NAME/ | grep "^ptPlans__${PLN:-nnFoundationCNN}__" | sed "s/.json$//" | head -1)
cat "$nnUNet_preprocessed/$NAME/provenance.json" 2>/dev/null || true
~/venvs/nnunet-master/bin/pip freeze 2>/dev/null | grep -i nnunet || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "== $NAME fold $FOLD $PL ${TR:-PretrainedTrainer_300ep} $(date)"
~/venvs/nnunet-master/bin/nnUNetv2_train_pretrained "$DID" 3d_fullres "$FOLD" -tr ${TR:-PretrainedTrainer_300ep} -p "$PL" ${CONT:-}
echo "== done $NAME fold $FOLD $(date)"
