#!/bin/bash
# v2 (2026-12-19): in-memory ensemble (ens2.py) of finished fold-5 models + scores like phase1/score.sh (bench-eval vs
# gold v10 and the hand labels). MODELS="DID:TRAINER:PLANS_PREFIX ..." (same DID), NAME = results/bench/phase1/<NAME>.
#   MODELS="18:PretrainedTrainer_300ep:nnFoundationCNN 18:PretrainedTrainer_Primusx_300ep:PrimusM_OpenMind_MAE" \
#   NAME=Dataset018_WoodR12_2026-12-18_ensF1T1 sbatch ens2.sh
# A 4th field gives another results root for that model (the replica: ~/v2/replica).
#SBATCH --job-name=v2-ens2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --exclude=cf-prod-node-021,cf-prod-node-022,cf-prod-node-023,cf-prod-node-024,cf-prod-node-025,cf-prod-node-026,cf-prod-node-038
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
set -euo pipefail
: "${MODELS:?}" "${NAME:?}"
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
export nnUNet_compile=f OMP_NUM_THREADS=8
dirs=(); DID=""
for m in $MODELS; do
  IFS=: read -r DID TR PLN ROOT <<< "$m"
  DN=$(cd $nnUNet_preprocessed && ls -d $(printf "Dataset%03d_*" "$DID") | head -1)
  PL=$(ls $nnUNet_preprocessed/$DN/ | grep "^ptPlans__${PLN}__" | sed "s/.json$//" | head -1)
  M=${ROOT:-$nnUNet_results}/$DN/${TR}__${PL}__3d_fullres
  [ -f "$M/fold_5/checkpoint_final.safetensors" ] || [ -f "$M/fold_5/checkpoint_final.pth" ] || { echo "NOT FINISHED $M"; exit 1; }
  dirs+=("$M")
done
DN=$(cd $nnUNet_preprocessed && ls -d $(printf "Dataset%03d_*" "$DID") | head -1)
PRE=$nnUNet_preprocessed/$DN/Spacing__0.65_0.40_0.65___Norm__Z
E=~/v2/ens/$NAME; mkdir -p "$E"
echo "== $NAME: ${dirs[*]} $(date)"
~/venvs/nnunet-master/bin/python ~/v2/run/ens2.py "$E" "$PRE" "$nnUNet_preprocessed/$DN/splits_final.json" 5 "${dirs[@]}"
[ -n "${CASES:-}" ] && { echo "== smoke done $(date)"; exit 0; }
cd ~/wood-defect-seg
export PATH="$HOME/.local/bin:$PATH"
ENV=$(poetry env info -p); CODE=~/v1/code_1244bd6
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$D PYTHONPATH=$CODE/src
GOLD=$(python -m wood_seg.versions gold-dir)
O=results/bench/phase1/$NAME; mkdir -p "$O"
n=$(ls $E/*.nii.gz | wc -l); [ "$n" = 21 ] || { echo "only $n cases"; exit 1; }
wood-seg bench-eval --pred-dir "$E" --gold-dir "$GOLD" --out "$O/official_gold.json" --workers 8 > /dev/null && echo "scored $O gold"
wood-seg bench-eval --pred-dir "$E" --gold-dir data/raw/labels --out "$O/official_hand.json" --workers 8 > /dev/null && echo "scored $O hand"
python3 ~/v2/run/summ.py results/bench/phase1/Dataset016_WoodFinal_2026-12-02/official_gold.json "$O/official_gold.json"
echo "== done $(date)"
