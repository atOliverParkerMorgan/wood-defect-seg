#!/bin/bash
# v2: paired comparison of every scored model with the Dataset016 fold-5 baseline (release 2026-12-02), gold and hand.
#SBATCH --job-name=v2-report
#SBATCH --partition=serial
#SBATCH --time=00:20:00
#SBATCH --mem=8G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
cd ~/wood-defect-seg
export PATH="$HOME/.local/bin:$PATH"; ENV=$(poetry env info -p); export PATH="$ENV/bin:$PATH" PYTHONPATH=$HOME/v1/code_1244bd6/src
B=results/bench/phase1; O=~/v2/report_$(date +%m%d_%H%M).md
{
echo "# v2 models vs the Dataset016 fold-5 baseline ($(date))"
for ref in gold hand; do
  echo; echo "## against the $ref"; echo ```
  others=$(ls $B/Dataset016_WoodFinal_2026-12-02_*/official_$ref.json $B/Dataset018_WoodR12_2026-12-18*/official_$ref.json 2>/dev/null)
  [ -n "$others" ] && wood-seg bench-compare $B/Dataset016_WoodFinal_2026-12-02/official_$ref.json $others || echo "(nothing scored yet)"
  echo ```
  python3 ~/v2/run/summ.py $B/Dataset016_WoodFinal_2026-12-02/official_$ref.json $others
done
} > $O 2>&1
cat $O
