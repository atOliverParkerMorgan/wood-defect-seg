#!/bin/bash
# Round 7 dry run: the gold parts bark-refined again with the round-6 bare-wood gate (hand bark veto), into a COPY of
# gold_bark, then final-gold into labels_final_v9b_dry. data/annotation/gold_bark and labels_final_v8 are not touched.
#SBATCH --job-name=gold-r7b
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=0-10:00:00
#SBATCH --mem=56G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code7b/src
PY=$(poetry env info -p)/bin/python; WS=$(dirname "$PY")/wood-seg
G=$HOME/rv8/gold_bark_r7b
[ -d $G ] || cp -r data/annotation/gold_bark $G
echo "== refine $(date)"
seq 0 20 | xargs -P 2 -I{} sh -c "\"$WS\" annotate bark-refine --gold --gold-gate --gold-root $G --index {} 2>&1 | tail -1"
echo "== final-gold $(date)"
seq 0 20 | xargs -P 2 -I{} sh -c "\"$WS\" annotate final-gold --index {} --out $HOME/rv8/labels_final_v9b_dry --report $HOME/rv8/final_gold_v9b_dry --gold-crack data/annotation/gold_crack_v3 --gold-bark $G 2>&1 | tail -1"
echo "== check $(date)"
P=data/nnUNet_results/Dataset012_WoodBench/PretrainedTrainer_300ep__ptPlans__nnFoundationCNN____Spacing__0.65_0.40_0.65___Norm__Z__3d_fullres/fold_5/validation
ls data/raw/labels_final_v8/*.nii.gz | xargs -n1 basename | sed "s/.nii.gz//" | GOLD=$HOME/rv8/labels_final_v9b_dry xargs -P 4 -n 1 $PY ~/rv8/code7b/scripts/review2/gold_bare.py $P > ~/rv8/gold_bare_v9b.jsonl
echo "== done $(date) $(ls ~/rv8/labels_final_v9b_dry | wc -l) files"
$(poetry env info -p)/bin/python ~/rv8/run/gold_diff.py data/raw/labels_final_v8 ~/rv8/labels_final_v9b_dry > ~/rv8/gold_diff_v8_v9b.jsonl; echo "== diff $(date)"
