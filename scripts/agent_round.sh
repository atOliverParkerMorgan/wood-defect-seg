#!/bin/bash
# One agent pass over the logs, from your laptop:
# pull each log's review tasks, have the agent decide, push the decisions back, then rebuild
# the final labels and the human review page on the cluster.
#
#   scripts/agent_round.sh                      # every log, Claude
#   scripts/agent_round.sh DUB_10 DUB_12        # just these
#   BACKEND=glm scripts/agent_round.sh          # GLM first pass (needs ~/.config/wood-seg/glm.env)
#   SECOND=claude scripts/agent_round.sh        # then Claude only where the first pass was unsure
#   CLAUDE_CONFIG_DIR=~/.claude-second SHARD=1/2 scripts/agent_round.sh   # second account, half the tasks
#
# Stops cleanly at a usage limit (exit 3); run it again after the reset to continue.
set -uo pipefail

HOST="${WOODSEG_CLUSTER:-cluster.in.fit.cvut.cz}"
REMOTE="${WOODSEG_REMOTE_REPO:-wood-defect-seg}"
BACKEND="${SECOND:-${BACKEND:-claude}}"
cd "$(dirname "$0")/.."
command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1 || true

if [ $# -gt 0 ]; then
  CASES=("$@")
else
  mapfile -t CASES < <(ssh -o BatchMode=yes "$HOST" "ls $REMOTE/data/annotation/cases")
fi

EXTRA=(--backend "$BACKEND")
[ -n "${MODEL:-}" ] && EXTRA+=(--model "$MODEL")
[ -n "${SHARD:-}" ] && EXTRA+=(--shard "$SHARD")
[ "$BACKEND" = "glm" ] && EXTRA+=(--env-file "${ENV_FILE:-$HOME/.config/wood-seg/glm.env}")
TAG="${SHARD:+_${SHARD/\//of}}"
if [ -n "${SECOND:-}" ]; then OUTNAME="agent_${BACKEND}_second${TAG}.jsonl"; else OUTNAME="agent_${BACKEND}${TAG}.jsonl"; fi

status=0
for c in "${CASES[@]}"; do
  d="data/annotation/cases/$c"
  echo "== $c =="
  scripts/annotation_sync.sh pull "$c" || { echo "skip $c (pull failed)"; continue; }
  args=("$d/tasks.json" --out "$d/$OUTNAME" "${EXTRA[@]}")
  if [ -n "${SECOND:-}" ]; then
    firsts=()
    for f in "$d"/agent_*.jsonl; do [ -e "$f" ] && [ "$(basename "$f")" != "$OUTNAME" ] && firsts+=("$f"); done
    if [ ${#firsts[@]} -eq 0 ]; then echo "skip $c (no first-pass decisions)"; continue; fi
    args+=(--second-opinion-of "${firsts[@]}")
  fi
  python3 scripts/agent_review.py review "${args[@]}"
  rc=$?
  [ -f "$d/$OUTNAME" ] && scripts/annotation_sync.sh push "$c"
  if [ $rc -eq 3 ]; then
    echo "usage limit reached at $c; decisions so far are pushed. Rerun later to continue."
    status=3
    break
  fi
done

echo "== rebuilding final labels + review page on the cluster =="
ssh -o BatchMode=yes "$HOST" "cd $REMOTE && sbatch scripts/submit_annotation_apply.sh"
exit $status
