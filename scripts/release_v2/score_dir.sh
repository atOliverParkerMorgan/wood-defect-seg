#!/bin/bash
# v2: score one folder of fold-5 validation predictions (the 21 gold parts) like phase1/score.sh: bench-eval vs gold v10
# and the hand labels -> results/bench/phase1/<NAME>/official_{gold,hand}.json.   PRED=<dir> NAME=<name> sbatch score_dir.sh
#SBATCH --job-name=v2-scoredir
#SBATCH --partition=cpu
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=56G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
set -euo pipefail
: "${PRED:?}" "${NAME:?}"
cd ~/wood-defect-seg
export PATH="$HOME/.local/bin:$PATH"
ENV=$(poetry env info -p); CODE=~/v1/code_1244bd6
export PATH="$ENV/bin:$PATH" WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$CODE/src OMP_NUM_THREADS=1
GOLD=$(python -m wood_seg.versions gold-dir)
O=results/bench/phase1/$NAME; mkdir -p "$O"
T=$(mktemp -d); ln -s "$PRED"/*.nii.gz "$T/"; n=$(ls $T | wc -l); [ "$n" = 21 ] || { echo "only $n cases"; exit 1; }
wood-seg bench-eval --pred-dir "$T" --gold-dir "$GOLD" --out "$O/official_gold.json" --workers 8 > /dev/null && echo "scored $O gold"
wood-seg bench-eval --pred-dir "$T" --gold-dir data/raw/labels --out "$O/official_hand.json" --workers 8 > /dev/null && echo "scored $O hand"
python3 ~/v2/run/summ.py results/bench/phase1/Dataset016_WoodFinal_2026-12-02/official_gold.json "$O/official_gold.json"
