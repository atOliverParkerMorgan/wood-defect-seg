#!/bin/bash
# Move annotation review material between the cluster and this machine (where Claude Code runs).
#
#   scripts/annotation_sync.sh pull gold            # gold tasks + images -> local
#   scripts/annotation_sync.sh pull DUB_10          # one log's tasks + images -> local
#   scripts/annotation_sync.sh pull review          # the human review page -> local (or review_insect)
#   scripts/annotation_sync.sh push gold|DUB_10     # agent decisions (agent_*.jsonl) -> cluster
#   scripts/annotation_sync.sh push-human FILE      # an exported review file -> data/annotation/human/
#   scripts/annotation_sync.sh pull bark_queue      # disputed bark sectors (agent tasks) -> local (or bark_review)
#   scripts/annotation_sync.sh push-bark-agent      # bark_queue/agent_bark.jsonl -> cluster
#   scripts/annotation_sync.sh push-bark FILE       # an exported bark review file -> data/annotation/human_bark/
#   scripts/annotation_sync.sh pull knot_review     # the knot review page -> local
#   scripts/annotation_sync.sh push-knot FILE       # an exported knot review file -> data/annotation/human_knot/
#   scripts/annotation_sync.sh pull rot_review      # the rot review page -> local
#   scripts/annotation_sync.sh push-rot FILE        # an exported rot review file -> data/annotation/human_rot/
#   scripts/annotation_sync.sh pull crack_review    # the crack review page -> local
#   scripts/annotation_sync.sh push-crack FILE      # an exported crack review file -> data/annotation/human_crack/
#   scripts/annotation_sync.sh pull-slicer DUB_10   # CT + final segmentation + agreement for Slicer
#   scripts/annotation_sync.sh push-corrected FILE DUB_10  # your Slicer-corrected labelmap -> cluster
#   scripts/annotation_sync.sh push-slicer-edits    # your edits from scripts/slicer_edit.sh -> cluster (the build reads them)
set -euo pipefail

HOST="${WOODSEG_CLUSTER:-cluster.in.fit.cvut.cz}"
REMOTE="${WOODSEG_REMOTE_REPO:-wood-defect-seg}"
cd "$(dirname "$0")/.."

command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1 || true

dir_for() {
  case "$1" in
    gold) echo "data/annotation/gold_benchmark" ;;
    review*|bark*|knot*|rot_*|crack_review) echo "data/annotation/$1" ;;
    *) echo "data/annotation/cases/$1" ;;
  esac
}

case "${1:-}" in
  pull)
    d=$(dir_for "$2")
    mkdir -p "$d"
    # one tar stream: copying ~1000 small images one by one over the VPN takes >10 min
    if [[ "$2" == review* || "$2" == bark* || "$2" == knot* || "$2" == rot_* || "$2" == crack_review ]]; then
      ssh -o BatchMode=yes "$HOST" "tar -C $REMOTE/$d -cf - ." | tar -C "$d" -xf -
    else
      ssh -o BatchMode=yes "$HOST" "tar -C $REMOTE/$d -cf - tasks.json crops" | tar -C "$d" -xf -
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
    ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE/data/annotation/human"
    scp -q "$2" "$HOST:$REMOTE/data/annotation/human/$(basename "$2")"
    echo "pushed $2 -> data/annotation/human/$(basename "$2")"
    ;;
  push-bark-agent)
    ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE/data/annotation/bark_queue"
    scp -q data/annotation/bark_queue/agent_bark.jsonl "$HOST:$REMOTE/data/annotation/bark_queue/"
    echo "pushed data/annotation/bark_queue/agent_bark.jsonl"
    ;;
  push-bark)
    ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE/data/annotation/human_bark"
    scp -q "$2" "$HOST:$REMOTE/data/annotation/human_bark/$(basename "$2")"
    echo "pushed $2 -> data/annotation/human_bark/$(basename "$2")"
    ;;
  push-knot)
    ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE/data/annotation/human_knot"
    scp -q "$2" "$HOST:$REMOTE/data/annotation/human_knot/$(basename "$2")"
    echo "pushed $2 -> data/annotation/human_knot/$(basename "$2")"
    ;;
  push-rot)
    ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE/data/annotation/human_rot"
    scp -q "$2" "$HOST:$REMOTE/data/annotation/human_rot/$(basename "$2")"
    echo "pushed $2 -> data/annotation/human_rot/$(basename "$2")"
    ;;
  push-crack)
    ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE/data/annotation/human_crack"
    scp -q "$2" "$HOST:$REMOTE/data/annotation/human_crack/$(basename "$2")"
    echo "pushed $2 -> data/annotation/human_crack/$(basename "$2")"
    ;;
  pull-slicer)
    c="$2"
    d="data/annotation/slicer/$c"
    mkdir -p "$d"
    scp -q "$HOST:$REMOTE/data/annotation/cases/$c/final/$c.seg.nrrd" "$d/"
    scp -q "$HOST:$REMOTE/data/annotation/cases/$c/agreement.nii.gz" "$d/"
    scp -q "$HOST:$REMOTE/predictions/round2_student/$c/_input/${c}_0000.nii.gz" "$d/"
    echo "pulled $d  (in Slicer: load_annotated(r\"$PWD/$d\"))"
    ;;
  push-slicer-edits)
    # the author's exact edits (data/annotation/slicer_edits/<log>.npz + .json), read by the label build
    # (wood_seg.annotation.slicer_edits); copies every file, so the cluster holds the same edits as this machine
    shopt -s nullglob
    files=(data/annotation/slicer_edits/*.npz data/annotation/slicer_edits/*.json)
    [ ${#files[@]} -eq 0 ] && { echo "no edits in data/annotation/slicer_edits/"; exit 1; }
    ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE/data/annotation/slicer_edits"
    scp -q "${files[@]}" "$HOST:$REMOTE/data/annotation/slicer_edits/"
    echo "pushed ${#files[@]} file(s) to data/annotation/slicer_edits/"
    ;;
  push-corrected)
    ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE/data/raw/labels_reviewed"
    scp -q "$2" "$HOST:$REMOTE/data/raw/labels_reviewed/$3.nii.gz"
    echo "pushed $2 -> data/raw/labels_reviewed/$3.nii.gz"
    ;;
  *)
    sed -n '2,20p' "$0"
    exit 1
    ;;
esac
