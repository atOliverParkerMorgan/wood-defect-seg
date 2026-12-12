#!/bin/bash
# Phase 1 scores for one dataset built by build.sh (and its alias), with wood-seg bench-eval:
#   DID     folds 0-4 pooled ("lolo"), 5 ("official"), 6 ("official_nostem"): against the gold and the hand labels
#   ALIAS   folds 0-4 pooled ("cv_stems", held-out logs against their own cropped labels in labelsTr), 5-9
#           ("scale_4s0" .. "scale_16s0") against the gold and the hand labels
# Result names carry the dataset and TAG (default: the release in the dataset's provenance.json), so a retrained
# model is never mistaken for an earlier one. A fold counts only when validation/summary.json exists and its
# predictions are exactly the fold's validation cases.
#   CODE=~/v1/code_<sha> DID=16 ALIAS_DID=17 sbatch scripts/release_v1/phase1/score.sh
# The gold parts are scored first, the whole logs (cv_stems) last. Whole logs need ~40 GB per worker at peak (the cpu
# partition ran out of memory on 2026-11-24 with 8 workers; job 19414 on amd peaked at 68 GB), so by default this runs
# on the single amd node; never start a second job of yours there while it runs. The gold parts need ~10 GB at 8
# workers, so they fit the cpu partition, and so do the whole logs with one worker:
#   sbatch --partition=cpu --mem=56G ... LOGS=0 score.sh                       # gold parts only
#   sbatch --partition=cpu --mem=60G ... PARTS=0 SCORE_WORKERS_LOGS=1 score.sh  # whole logs only, one at a time
#SBATCH --job-name=p1-score
#SBATCH --partition=amd
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --mem=400G
#SBATCH --cpus-per-task=16
#SBATCH --output=/home/morgaoli/v1/logs/%x_%j.log
set -uo pipefail
: "${CODE:?set CODE=~/v1/code_<sha>}" "${DID:?set DID}"
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
ENV=$(poetry env info -p)
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$CODE/src OMP_NUM_THREADS=1
D=$PWD/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
GOLD=${GOLD:-$(python -m wood_seg.versions gold-dir)}
HAND=${HAND:-data/raw/labels}
W=${SCORE_WORKERS:-8}
WL=${SCORE_WORKERS_LOGS:-$W}
PARTS=${PARTS:-1} LOGS=${LOGS:-1}
T=${TRAINER_DIR:-PretrainedTrainer_300ep__ptPlans__nnFoundationCNN____Spacing__0.65_0.40_0.65___Norm__Z__3d_fullres}
name_of() { (cd "$nnUNet_preprocessed" && ls -d $(printf "Dataset%03d_*" "$1") | head -1); }
NAME=$(name_of "$DID")
TAG=${TAG:-$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['release'].rstrip('/').split('final_labels_')[-1])" \
  "$nnUNet_preprocessed/$NAME/provenance.json" 2>/dev/null || echo untagged)}
O=results/bench/phase1/${NAME}_${TAG}; mkdir -p "$O"
echo "== $NAME (tag $TAG) -> $O, gold $GOLD $(date)"

# ev OUT REF DATASET FOLD...: pool the folds' validation predictions and score them
ev() {
  local out=$1 ref=$2 name=$3; shift 3
  [ -s "$out" ] && { echo "have $out"; return; }
  local tmp; tmp=$(mktemp -d)
  for k in "$@"; do
    local d=$nnUNet_results/$name/$T/fold_$k
    [ -s "$d/validation/summary.json" ] || { echo "SKIP $out: $d is not finished"; rm -rf "$tmp"; return; }
    local want have
    want=$(python3 -c "import json,sys; print(' '.join(sorted(json.load(open(sys.argv[1]))[int(sys.argv[2])]['val'])))" \
      "$nnUNet_preprocessed/$name/splits_final.json" "$k")
    have=$(ls "$d"/validation/*.nii.gz | xargs -n1 basename | sed 's/\.nii\.gz$//' | sort | tr '\n' ' ' | sed 's/ $//')
    [ "$want" = "$have" ] || { echo "SKIP $out: fold $k predicted [$have], its validation set is [$want]"; rm -rf "$tmp"; return; }
    ln -sf "$d"/validation/*.nii.gz "$tmp/"
  done
  wood-seg bench-eval --pred-dir "$tmp" --gold-dir "$ref" --out "$out" --workers "${EVW:-$W}" > /dev/null \
    && echo "scored $out ($(ls "$tmp" | wc -l) cases)" || echo "FAILED $out"
  rm -rf "$tmp"
}
both() { local n=$1 ds=$2; shift 2; ev "$O/${n}_gold.json" "$GOLD" "$ds" "$@"; ev "$O/${n}_hand.json" "$HAND" "$ds" "$@"; }

[ -n "${ALIAS_DID:-}" ] && A=$(name_of "$ALIAS_DID")
if [ "$PARTS" = 1 ]; then  # the 21 gold parts
  both official "$NAME" 5
  both official_nostem "$NAME" 6
  both lolo "$NAME" 0 1 2 3 4
  if [ -n "${A:-}" ]; then
    i=5; for n in 4s0 4s1 8s0 8s1 16s0; do both "scale_$n" "$A" $i; i=$((i + 1)); done
  fi
fi
if [ "$LOGS" = 1 ] && [ -n "${A:-}" ]; then  # whole logs, against their own labels
  EVW=$WL ev "$O/cv_stems_labels.json" "$nnUNet_raw/$A/labelsTr" "$A" 0 1 2 3 4
fi
echo "== done $(date)"
