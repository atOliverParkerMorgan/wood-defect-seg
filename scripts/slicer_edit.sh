#!/bin/bash
# Fix a log's labels in 3D Slicer: paint, draw or click pieces on the CT to give them the right class.
#
#   scripts/slicer_edit.sh DUB_36              # the newest release's DUB_36, in edit mode
#   OFFLINE=1 scripts/slicer_edit.sh DUB_36    # without the cluster (the CT must be cached already)
#
# It opens the release browser (scripts/slicer_all.sh) on the log in edit mode: three large slice views on the CT, a
# class palette (keys 0-6) and the tools P paint, D draw, L level tracing, C click a piece (all of it takes the class).
# Edits are saved (Ctrl+S, every few minutes, on leaving the log or Slicer) as exact voxels into
# data/annotation/slicer_edits/<log>.npz, never into the release; the label build applies them last, so a rebuild
# keeps them (send them to the cluster with scripts/annotation_sync.sh push-slicer-edits). How to: docs/SLICER.md.
set -euo pipefail

case="${1:-}"
[ -n "$case" ] && [ $# -eq 1 ] || { sed -n '2,12p' "$0"; exit 1; }
cd "$(dirname "$0")/.."
# editing needs the CT under the labels: fetch it first when it is not cached (~500 MB over the VPN)
if [ -z "${OFFLINE:-}" ] && ! ls "data/release_ct/${case}_0000.nii.gz" >/dev/null 2>&1; then
  echo "fetching the CT of $case first (~500 MB over the VPN) ..."
  scripts/slicer_review.sh --fetch "$case"
fi
EDIT=1 exec scripts/slicer_all.sh "$case"
