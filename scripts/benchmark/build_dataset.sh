#!/bin/bash
# Dataset012_WoodBench: the 21 gold parts (GOLD) + the 31 logs of the release (RELEASE; scan ends cropped by
# `prepare`), both by default the current ones of configs/versions.json (built on 2026-11-18 from release
# 2026-11-18 and gold v8, job 17825, code 8c7e55e),
# the plans of Dataset011 (ResEnc-L, patch 224x128x224 at 0.65 x 0.40 x 0.65 mm), and the benchmark folds
# (`gen-splits --benchmark`).
#   sbatch scripts/benchmark/build_dataset.sh            (from the data repo; code via BENCH_CODE)
#SBATCH --job-name=bench-build
#SBATCH --partition=cpu
#SBATCH --time=24:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=slurm_logs/%x_%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ENV=$(poetry env info -p)
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=${BENCH_CODE:-$PWD}/src
RELEASE=${RELEASE:-$(python -m wood_seg.versions release-dir)}
GOLD=${GOLD:-$(python -m wood_seg.versions gold-dir)}
[ -d "$RELEASE/logs" ] && [ -d "$GOLD" ] || { echo "missing '$RELEASE/logs' or '$GOLD'"; exit 1; }
L=data/bench_labels
rm -rf "$L" && mkdir -p "$L/gold" "$L/logs"
for f in "$GOLD"/*.nii.gz; do ln -s "$PWD/$f" "$L/gold/"; done
for f in "$RELEASE"/logs/*.nii.gz; do ln -s "$PWD/$f" "$L/logs/"; done
echo "gold $(ls $L/gold | wc -l), logs $(ls $L/logs | wc -l)"
rm -rf data/nnUNet_raw/Dataset012_WoodBench data/nnUNet_preprocessed/Dataset012_WoodBench
wood-seg prepare --images data/raw/images --images data/pseudo/images --labels "$L/gold" --labels "$L/logs" \
  --dataset-id 12 --dataset-name WoodBench
# 6 workers needed > 60 GB on whole logs (job 17760, 2026-11-17: OOM in nnUNetv2_preprocess); 2 fit
wood-seg plan --dataset-id 12 --plans-from 11 --np "${NP:-2}"
wood-seg gen-splits --dataset-id 12 --benchmark
echo "== Dataset012_WoodBench built"
