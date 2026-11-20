#!/bin/bash
# Round 4: ITEMS (L<n> = log n of the 31, G<n> = gold part n) PAR at a time in ONE job on the amd node (never two of the
# user jobs on one node: end-of-job kills). Exits non-zero if any item failed, so jobs waiting afterok do not start.
#SBATCH --job-name=rv7-all
#SBATCH --partition=amd
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv7/logs/%x_%j.log
set -uo pipefail
export CASES=all
echo $ITEMS | tr " " "\n" | xargs -P "${PAR:-8}" -I{} bash ~/rv7/run/fin_one.sh {}
s=$?; echo "all done $(date) xargs exit $s"; exit $s
