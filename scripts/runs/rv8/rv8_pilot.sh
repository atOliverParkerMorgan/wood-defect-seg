#!/bin/bash
# Round 6 pilot: the 11 logs with new drawings (bark-refined) and 3 controls for the gallery step, in ONE job on the
# amd node (xargs; never two of the user jobs on one node).
#SBATCH --job-name=rv8-pilot
#SBATCH --partition=amd
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
set -uo pipefail
export CASES=DUB_23,DUB_24,DUB_25,DUB_26,DUB_27,DUB_28,DUB_29,DUB_30,DUB_31,DUB_34,DUB_35,DUB_19,DUB_16,DUB_10
export REFINE=DUB_23,DUB_24,DUB_25,DUB_26,DUB_27,DUB_28,DUB_29,DUB_30,DUB_31,DUB_34,DUB_35
seq 0 13 | sed "s/^/L/" | xargs -P 7 -I{} bash ~/rv8/run/fin_one.sh {}
s=$?; echo "all done $(date) xargs exit $s"; exit $s
