#!/bin/bash
# Round 4: DUB_13 and DUB_4 again (the crack-mouth pin fix 30e49b4) and the 21 gold parts, PAR at a time, in ONE job on
# the amd node: any job of the user that ends on a node kills all the user processes there (the gold array 17344 lost 19
# of 21 parts that way). Exits non-zero if any item failed, so jobs waiting afterok do not start.
#SBATCH --job-name=rv6-fin
#SBATCH --partition=amd
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv6/logs/%x_%j.log
set -uo pipefail
export CASES=DUB_4,DUB_13
{ echo L0; echo L1; seq 0 20 | sed "s/^/G/"; } | xargs -P "${PAR:-8}" -I{} bash ~/rv6/run/fin_one.sh {}
s=$?; echo "all done $(date) xargs exit $s"; exit $s
