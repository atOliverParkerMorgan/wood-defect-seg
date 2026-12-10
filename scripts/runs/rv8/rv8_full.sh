#!/bin/bash
# Round 6 (2026-11-18): the 31 logs (bark-refined where new bark/wood drawings or rulings are) and the 21 gold parts, PAR at a
# time, in ONE job on the amd node (end-of-job kills, CLAUDE.md gotcha #3). Exits non-zero if any item failed.
#SBATCH --job-name=rv8-full
#SBATCH --partition=amd
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
set -uo pipefail
export CASES=all REFINE=DUB_10,DUB_12,DUB_13,DUB_14,DUB_15,DUB_16,DUB_17,DUB_18,DUB_19,DUB_20,DUB_21,DUB_22,DUB_23,DUB_24,DUB_25,DUB_26,DUB_27,DUB_28,DUB_29,DUB_30,DUB_31,DUB_34,DUB_35,DUB_36,DUB_40,DUB_6,DUB_8,DUB_9
{ seq 0 30 | sed "s/^/L/"; seq 0 20 | sed "s/^/G/"; } | xargs -P "${PAR:-8}" -I{} bash ~/rv8/run/fin_one.sh {}
s=$?; echo "all done $(date) xargs exit $s"; exit $s
