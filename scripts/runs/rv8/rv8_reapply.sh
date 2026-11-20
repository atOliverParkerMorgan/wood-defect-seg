#!/bin/bash
# Round 6 (2026-11-18): the 31 logs (bark-refined where new bark/wood drawings or rulings are) and the 21 gold parts, PAR at a
# time, in ONE job on the amd node (end-of-job kills, CLAUDE.md gotcha #3). Exits non-zero if any item failed.
#SBATCH --job-name=rv8-reapply
#SBATCH --partition=amd
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
set -uo pipefail
export CASES=all REFINE=
{ seq 0 30 | sed "s/^/L/"; seq 0 20 | sed "s/^/G/"; } | xargs -P "${PAR:-8}" -I{} bash ~/rv8/run/fin_one.sh {}
s=$?; echo "all done $(date) xargs exit $s"; exit $s
