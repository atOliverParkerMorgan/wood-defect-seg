#!/bin/bash
# Round 5 (2026-11-14): the 31 logs (bark-refined where new bark/wood drawings are) and the 21 gold parts, PAR at a
# time, in ONE job on the amd node (end-of-job kills, CLAUDE.md gotcha #3). Exits non-zero if any item failed.
#SBATCH --job-name=rv7-full
#SBATCH --partition=amd
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv7/logs/%x_%j.log
set -uo pipefail
export CASES=all REFINE=DUB_4,DUB_36,DUB_39,DUB_40
{ seq 0 30 | sed "s/^/L/"; seq 0 20 | sed "s/^/G/"; } | xargs -P "${PAR:-8}" -I{} bash ~/rv7/run/fin_one.sh {}
s=$?; echo "all done $(date) xargs exit $s"; exit $s
