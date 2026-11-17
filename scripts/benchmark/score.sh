#!/bin/bash
# Score held-out predictions against the gold parts with `wood-seg bench-eval`, one result per model:
#   existing models (Dataset002 configs, folds 0-4; Dataset011 e02, folds 31-35) and benchmark arms (Dataset012,
#   folds 0-4 pooled = "lolo", fold 5 = "official"). Results in results/bench/<name>.json, a table on stdout.
#   sbatch scripts/benchmark/score.sh
#SBATCH --job-name=bench-score
#SBATCH --partition=cpu
#SBATCH --time=2-00:00:00
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ENV=$(poetry env info -p)
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=${BENCH_CODE:-$PWD}/src
GOLD=${GOLD:-data/raw/labels_final_v2}
OUT=results/bench; mkdir -p $OUT
R=data/nnUNet_results
score() {  # name, fold dirs...
  local name=$1; shift
  [ -s "$OUT/$name.json" ] && { echo "have $name"; return; }
  local tmp; tmp=$(mktemp -d)
  for d in "$@"; do for f in "$d"/validation/*.nii.gz; do [ -e "$f" ] && ln -sf "$PWD/$f" "$tmp/"; done; done
  n=$(ls "$tmp" | wc -l)
  if [ "$n" -ge 1 ]; then wood-seg bench-eval --pred-dir "$tmp" --gold-dir "$GOLD" --out "$OUT/$name.json" > /dev/null && echo "scored $name ($n cases)"; fi
  rm -rf "$tmp"
}
for t in $R/Dataset002_WoodDefects/nnUNetTrainerWoodDefect_*__nnUNetResEncUNetLPlans__3d_fullres; do
  e=$(basename "$t" | sed 's/nnUNetTrainerWoodDefect_//; s/__.*//')
  score "d2_${e}" "$t"/fold_[0-4]
done
t=$R/Dataset011_WoodDefects/nnUNetTrainerWoodDefect_e02_baseline__nnUNetResEncUNetLPlans__3d_fullres
score "d11_e02_baseline" "$t"/fold_3[1-5]
for t in $R/Dataset012_WoodBench/nnUNetTrainerWoodDefect_b*__*; do
  [ -d "$t" ] || continue
  e=$(basename "$t" | sed 's/nnUNetTrainerWoodDefect_//; s/__.*//')
  score "d12_${e}_lolo" "$t"/fold_[0-4]
  score "d12_${e}_official" "$t"/fold_5
done
wood-seg bench-table $OUT/*.json
