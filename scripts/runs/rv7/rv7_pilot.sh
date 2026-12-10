#!/bin/bash
# Round 5 (2026-11-14) pilot: the four logs with new drawings, bark-refined, in ONE job on the amd node (xargs).
#SBATCH --job-name=rv7-pilot
#SBATCH --partition=amd
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv7/logs/%x_%j.log
set -uo pipefail
export CASES=all REFINE=DUB_4,DUB_36,DUB_39,DUB_40
echo L26 L24 L25 L27 | tr " " "\n" | xargs -P 4 -I{} bash ~/rv7/run/fin_one.sh {}
s=$?; echo "all done $(date) xargs exit $s"; exit $s
