#!/bin/bash
# Round 4: the logs of CASES with list positions FROM..TO, PAR at a time, on the single amd node (500 GB): one job, so
# no other job of the user ends on the node (those end-of-job kills). Each log as rv6_log.sh does it.
#SBATCH --job-name=rv6-amd
#SBATCH --partition=amd
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv6/logs/%x_%j.log
set -uo pipefail
mkdir -p ~/rv6/logs/amd
seq "$FROM" "$TO" | xargs -P "${PAR:-6}" -I{} sh -c 'SLURM_ARRAY_TASK_ID={} bash ~/rv6/run/rv6_log.sh > ~/rv6/logs/amd/log_{}.log 2>&1; echo "task {} exit $?"'
echo "all done $(date)"
