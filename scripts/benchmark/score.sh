#!/bin/bash
# Score held-out predictions against the gold parts with `wood-seg bench-eval`, one result per model:
#   existing models (Dataset002 configs, folds 0-4; Dataset011 e02, folds 31-35) and benchmark arms (Dataset012,
#   folds 0-4 pooled = "lolo", fold 5 = "official"). A table per gold set on stdout.
#   sbatch scripts/benchmark/score.sh
#
# Two gold sets, each in its own folder (a model already scored there is skipped):
#   results/bench/<GOLD_TAG>/  GOLD, the final gold (default: the current gold of configs/versions.json): the hand labels passed through the same
#       bark layer, crack redraw, background, void and reconcile steps as the 31 logs. The benchmark's main number,
#       but for Bark, Background/wood and crack width it partly measures agreement with those rules.
#   results/bench/hand/        HAND, the hand labels (data/raw/labels, CVAT), which no rule has touched: the
#       independent check for Knot, Rot and Insect damage. Their bark inner edge, crack width (the gap plus about a
#       voxel on each side) and air filled as wood on some slices differ from the gold, so read Bark, Crack and
#       Healthy wood from the first table only.
#SBATCH --job-name=bench-score
#SBATCH --partition=cpu
#SBATCH --time=2-00:00:00
#SBATCH --mem=56G
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --output=slurm_logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ENV=$(poetry env info -p)
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=${BENCH_CODE:-$PWD}/src
GOLD=${GOLD:-$(python -m wood_seg.versions gold-dir)}
[ -d "$GOLD" ] || { echo "no gold folder '$GOLD' (GOLD, or current.gold in configs/versions.json)"; exit 1; }
GOLD_TAG=${GOLD_TAG:-$(basename "$GOLD")}
HAND=${HAND:-data/raw/labels}
HAND_TAG=${HAND_TAG:-hand}   # results/bench/<HAND_TAG>/: set another to rescore with newer metrics
W=${SCORE_WORKERS:-6}   # cases in parallel: a gold part peaks at ~5.6 GB, one model ~45 min serial
export OMP_NUM_THREADS=1
R=data/nnUNet_results
# the benchmark arms first (Dataset012), then the earlier models
score() {  # out dir, gold dir, name, fold dirs...
  local out=$1 gold=$2 name=$3; shift 3
  mkdir -p "$out"
  [ -s "$out/$name.json" ] && { echo "have $out/$name"; return; }
  local d; for d in "$@"; do  # nnU-Net writes validation/summary.json last: without it the fold is still predicting
    if [ -d "$d/validation" ] && [ ! -s "$d/validation/summary.json" ]; then echo "incomplete $d: $name not scored"; return; fi
  done
  local tmp; tmp=$(mktemp -d)
  for d in "$@"; do for f in "$d"/validation/*.nii.gz; do [ -e "$f" ] && ln -sf "$PWD/$f" "$tmp/"; done; done
  n=$(ls "$tmp" | wc -l)
  if [ "$n" -ge 1 ]; then wood-seg bench-eval --pred-dir "$tmp" --gold-dir "$gold" --out "$out/$name.json" --workers "$W" > /dev/null && echo "scored $out/$name ($n cases)"; fi
  rm -rf "$tmp"
}
both() {  # name, fold dirs...
  score "results/bench/$GOLD_TAG" "$GOLD" "$@"
  score "results/bench/$HAND_TAG" "$HAND" "$@"
}
for t in $R/Dataset012_WoodBench/nnUNetTrainerWoodDefect_b*__*; do
  [ -d "$t" ] || continue
  e=$(basename "$t" | sed 's/nnUNetTrainerWoodDefect_//; s/__.*//')
  both "d12_${e}_lolo" "$t"/fold_[0-4]
  both "d12_${e}_official" "$t"/fold_5
done
# b05 (nnFoundationCNN fine-tune, PretrainedTrainer_300ep) and b05c (the same from scratch, PretrainedTrainer), trained
# with nnU-Net master on the ptPlans of `nnUNetv2_preprocess_like_nnssl` (~/bench/run/b05_*.sh on the cluster)
for t in $R/Dataset012_WoodBench/PretrainedTrainer*__ptPlans__*; do
  [ -d "$t" ] || continue
  e=$(basename "$t" | sed 's/__.*//; s/^PretrainedTrainer_300ep$/b05_pretrained/; s/^PretrainedTrainer$/b05c_scratch/')
  both "d12_${e}_official" "$t"/fold_5
done
# then the models trained on earlier labels (references)
for t in $R/Dataset002_WoodDefects/nnUNetTrainerWoodDefect_*__nnUNetResEncUNetLPlans__3d_fullres; do
  e=$(basename "$t" | sed 's/nnUNetTrainerWoodDefect_//; s/__.*//')
  both "d2_${e}" "$t"/fold_[0-4]
done
t=$R/Dataset011_WoodDefects/nnUNetTrainerWoodDefect_e02_baseline__nnUNetResEncUNetLPlans__3d_fullres
both "d11_e02_baseline" "$t"/fold_3[1-5]
echo "== against $GOLD (all classes; Bark, wood and crack width follow the labelling rules)"
wood-seg bench-table results/bench/"$GOLD_TAG"/*.json
echo "== against the hand labels $HAND (read Knot, Rot and Insect here)"
wood-seg bench-table results/bench/"$HAND_TAG"/*.json
