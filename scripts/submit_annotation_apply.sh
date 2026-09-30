#!/bin/bash
# CPU Slurm job: rebuild every log's final labelmap from its defaults, agent decisions
# (data/annotation/cases/<log>/agent_*.jsonl) and human decisions (data/annotation/human/*.json),
# then regenerate the human review page for whatever is still open.
#
# Usage (from repo root):
#   sbatch scripts/submit_annotation_apply.sh
#SBATCH --job-name=wood-annot-apply
#SBATCH --partition=cpu
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%j.log

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # poetry lives here; not on PATH in a non-login shell
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs
export WOODSEG_DATA_ROOT="${WOODSEG_DATA_ROOT:-$PWD/data}"
export MPLBACKEND=Agg

poetry run wood-seg annotate apply-all --min-agent-conf "${MIN_AGENT_CONF:-0.7}"
poetry run wood-seg annotate review-queue --min-agent-conf "${MIN_AGENT_CONF:-0.7}"
echo "== apply + review queue done =="
