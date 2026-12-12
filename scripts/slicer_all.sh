#!/bin/bash
# All logs of a label release in 3D Slicer: every log's defects side by side in 3D, and a panel to open any log at
# full resolution (labels in the slice views and in 3D, the CT underneath once fetched).
#
#   scripts/slicer_all.sh                     # the newest release on the cluster, opens the 3D overview
#   scripts/slicer_all.sh DUB_36              # ... and opens DUB_36 at full resolution instead
#   RELEASE_ID=2026-12-01 scripts/slicer_all.sh
#   scripts/slicer_all.sh --prepare           # only pull the labels and make the overview copies and surfaces
#   OFFLINE=1 scripts/slicer_all.sh           # never contact the cluster: the newest release on this machine
#   EDIT=1 scripts/slicer_all.sh DUB_36       # DUB_36 in edit mode (what scripts/slicer_edit.sh does)
#
# First use pulls the release's labels (~140 MB for 31 logs), volumes.csv and README into
# data/release/final_labels_<id>/ (checked against the release's SHA256SUMS on every start) and makes 2 mm copies,
# 3D surfaces and a defect index in data/release_overview/<id>/ with Slicer's own Python (~10 minutes once). A log's
# CT (~500 MB) is copied into data/release_ct/ (shared with scripts/slicer_review.sh) when the log is opened, or for
# all logs before a talk with `scripts/slicer_review.sh --fetch all` or Fetch all CTs in the panel. The VPN to the cluster is brought up when needed; without the cluster the newest release
# already on this machine opens as it is. How to use the panel: docs/SLICER.md.
set -euo pipefail

HOST="${WOODSEG_CLUSTER:-cluster.in.fit.cvut.cz}"
REMOTE="${WOODSEG_REMOTE_REPO:-wood-defect-seg}"
SLICER="${SLICER:-$HOME/.local/share/Slicer/Slicer}"
PYSLICER="$(dirname "$SLICER")/bin/PythonSlicer"
START="${1:-overview}"
cd "$(dirname "$0")/.."
ROOT="$PWD"

vpn() { command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1 || true; }
[ -x "$SLICER" ] || { echo "3D Slicer not found at $SLICER (set SLICER=/path/to/Slicer)"; exit 1; }

online=0
if [ -z "${OFFLINE:-}" ]; then
  vpn
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" true 2>/dev/null && online=1
fi
local_newest() { ls -d data/release/final_labels_*/logs 2>/dev/null | sort | tail -1 | sed 's#.*final_labels_##; s#/logs##'; }
if [ -n "${RELEASE_ID:-}" ]; then
  RID="$RELEASE_ID"
elif [ "$online" = 1 ]; then
  RID="$(ssh "$HOST" "ls -d $REMOTE/data/release/final_labels_* | sort | tail -1" | sed 's#.*final_labels_##')"
else
  RID="$(local_newest)"
  echo "cluster not reachable: opening the newest release on this machine"
fi
[ -n "$RID" ] || { echo "no release found (cluster not reachable and none under data/release/)"; exit 1; }
REL="data/release/final_labels_$RID"
OV="data/release_overview/$RID"
echo "release $RID"

# the release's labels, volumes and README, pulled once and checked against its checksums on every start
mkdir -p "$REL"
if [ "$online" = 1 ] && ssh "$HOST" "cat $REMOTE/$REL/SHA256SUMS" > "$REL/SHA256SUMS.new" 2>/dev/null; then
  mv "$REL/SHA256SUMS.new" "$REL/SHA256SUMS"
else
  rm -f "$REL/SHA256SUMS.new"
  if [ "$online" = 1 ]; then echo "no SHA256SUMS for $RID on the cluster: using the local copy as it is"; fi
fi
want=$(grep -E ' (\./)?(logs/[^ ]+\.seg\.nrrd|volumes\.csv|README\.md)$' "$REL/SHA256SUMS" 2>/dev/null || true)
if [ -n "$want" ] && ! (cd "$REL" && echo "$want" | sha256sum -c --quiet >/dev/null 2>&1); then
  [ "$online" = 1 ] || { echo "the local copy of $REL is incomplete and the cluster is not reachable"; exit 1; }
  free_mb=$(df -Pm "$ROOT" | awk 'NR==2{print $4}')
  [ "$free_mb" -gt 1000 ] || { echo "only ${free_mb} MB free here; the labels need ~200 MB plus room"; exit 1; }
  echo "pulling the labels of $RID (~140 MB) ..."
  ssh "$HOST" "cd $REMOTE && tar cf - $REL/logs/*.seg.nrrd $REL/provenance/*/meta.json $REL/volumes.csv $REL/README.md" \
    | tar xf - -C "$ROOT"
  (cd "$REL" && echo "$want" | sha256sum -c --quiet) || { echo "checksums of the pulled labels do not match"; exit 1; }
fi
ls "$REL"/logs/*.seg.nrrd >/dev/null 2>&1 || { echo "no labels in $REL"; exit 1; }

# 2 mm copies, 3D surfaces and the defect index (once per release; later starts only check them)
"$PYSLICER" slicer/overview_cache.py "$REL" "$OV"

[ "$START" = "--prepare" ] && { echo "ready: $REL, $OV"; exit 0; }

# Show log fetches a missing CT by itself, unless OFFLINE; EDIT=1 opens the log in edit mode (scripts/slicer_edit.sh)
FETCH=True; [ -n "${OFFLINE:-}" ] && FETCH=False
EDIT_PY=False; [ -n "${EDIT:-}" ] && EDIT_PY=True
# one line: Slicer rejects --python-code containing newlines
exec "$SLICER" --no-splash --python-code \
  "exec(open(r'$ROOT/slicer/browse_release.py').read()); browse_release(r'$ROOT/$REL', r'$ROOT/$OV', r'$ROOT/data/release_ct', r'$HOST', r'$REMOTE', r'$START', fetch=$FETCH, root=r'$ROOT', edit=$EDIT_PY)"
