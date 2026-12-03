#!/bin/bash
# All logs of a label release in 3D Slicer: every log's defects side by side in 3D, and a panel to open any log at
# full resolution (labels in the slice views and in 3D, the CT underneath once fetched).
#
#   scripts/slicer_all.sh                     # the newest release on the cluster, opens the 3D overview
#   scripts/slicer_all.sh DUB_36              # ... and opens DUB_36 at full resolution instead
#   RELEASE_ID=2026-12-01 scripts/slicer_all.sh
#   scripts/slicer_all.sh --prepare           # only pull the labels and make the overview copies
#
# First use pulls the release's labels (~140 MB for 31 logs) into data/release/final_labels_<id>/ (checked against
# the release's SHA256SUMS on every start) and makes small 2 mm copies for the overview in data/release_overview/<id>/
# with Slicer's own Python (a few minutes once). A log's CT (~500 MB) is copied only when asked, from the panel, into
# data/release_ct/ (shared with scripts/slicer_review.sh). The VPN to the cluster is brought up when needed.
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

vpn
RID="${RELEASE_ID:-$(ssh -o ConnectTimeout=10 "$HOST" "ls -d $REMOTE/data/release/final_labels_* | sort | tail -1" \
  | sed 's#.*final_labels_##')}"
[ -n "$RID" ] || { echo "no release found on $HOST"; exit 1; }
REL="data/release/final_labels_$RID"
OV="data/release_overview/$RID"
echo "release $RID"

# the release's labels, pulled once and checked against its checksums on every start
mkdir -p "$REL"
if ssh -o ConnectTimeout=10 "$HOST" "cat $REMOTE/$REL/SHA256SUMS" > "$REL/SHA256SUMS.new" 2>/dev/null; then
  mv "$REL/SHA256SUMS.new" "$REL/SHA256SUMS"
else
  rm -f "$REL/SHA256SUMS.new"
  echo "cluster not reachable: using the local copy of $REL as it is"
fi
want=$(grep -E ' \./logs/[^ ]+\.seg\.nrrd$| logs/[^ ]+\.seg\.nrrd$' "$REL/SHA256SUMS" 2>/dev/null || true)
if [ -n "$want" ] && ! (cd "$REL" && echo "$want" | sha256sum -c --quiet >/dev/null 2>&1); then
  free_mb=$(df -Pm "$ROOT" | awk 'NR==2{print $4}')
  [ "$free_mb" -gt 1000 ] || { echo "only ${free_mb} MB free here; the labels need ~200 MB plus room"; exit 1; }
  echo "pulling the labels of $RID (~140 MB) ..."
  vpn
  ssh "$HOST" "cd $REMOTE && tar cf - $REL/logs/*.seg.nrrd $REL/provenance/*/meta.json" | tar xf - -C "$ROOT"
  (cd "$REL" && echo "$want" | sha256sum -c --quiet) || { echo "checksums of the pulled labels do not match"; exit 1; }
fi
ls "$REL"/logs/*.seg.nrrd >/dev/null 2>&1 || { echo "no labels in $REL"; exit 1; }

# small copies for the 3D overview (once per release)
"$PYSLICER" slicer/overview_cache.py "$REL" "$OV"

[ "$START" = "--prepare" ] && { echo "ready: $REL, $OV"; exit 0; }

# one line: Slicer rejects --python-code containing newlines
exec "$SLICER" --no-splash --python-code \
  "exec(open(r'$ROOT/slicer/browse_release.py').read()); browse_release(r'$ROOT/$REL', r'$ROOT/$OV', r'$ROOT/data/release_ct', r'$HOST', r'$REMOTE', r'$START')"
