#!/bin/bash
# Move annotation review material between the cluster and this machine (where Claude Code runs).
#
#   scripts/annotation_sync.sh pull gold            # gold tasks + images -> local
#   scripts/annotation_sync.sh pull DUB_10          # one log's tasks + images -> local
#   scripts/annotation_sync.sh pull review          # the human review page -> local
#   scripts/annotation_sync.sh push gold|DUB_10     # agent decisions (agent_*.jsonl) -> cluster
#   scripts/annotation_sync.sh push-human FILE DUB_10   # an exported review file -> that log's folder
set -euo pipefail

HOST="${WOODSEG_CLUSTER:-cluster.in.fit.cvut.cz}"
REMOTE="${WOODSEG_REMOTE_REPO:-wood-defect-seg}"
cd "$(dirname "$0")/.."

command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1 || true

dir_for() {
  case "$1" in
    gold) echo "data/annotation/gold_benchmark" ;;
    review) echo "data/annotation/review" ;;
    *) echo "data/annotation/cases/$1" ;;
  esac
}

case "${1:-}" in
  pull)
    d=$(dir_for "$2")
    mkdir -p "$d"
    if [ "$2" = "review" ]; then
      scp -rq "$HOST:$REMOTE/$d/." "$d/"
    else
      scp -q "$HOST:$REMOTE/$d/tasks.json" "$d/"
      scp -rq "$HOST:$REMOTE/$d/crops" "$d/"
    fi
    echo "pulled $d"
    ;;
  push)
    d=$(dir_for "$2")
    shopt -s nullglob
    files=("$d"/agent_*.jsonl)
    [ ${#files[@]} -eq 0 ] && { echo "no agent_*.jsonl in $d"; exit 1; }
    scp -q "${files[@]}" "$HOST:$REMOTE/$d/"
    echo "pushed ${#files[@]} file(s) to $d"
    ;;
  push-human)
    d=$(dir_for "$3")
    scp -q "$2" "$HOST:$REMOTE/$d/human_decisions.json"
    echo "pushed $2 -> $d/human_decisions.json"
    ;;
  *)
    sed -n '2,9p' "$0"
    exit 1
    ;;
esac
