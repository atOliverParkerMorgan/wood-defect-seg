#!/bin/bash
# Open a case of the final-label release in 3D Slicer, CT underneath.
#
#   scripts/slicer_review.sh DUB_13          # a log: CT pulled from the cluster on first use
#   scripts/slicer_review.sh dub_11_part0    # a gold part: CT is already local
#   scripts/slicer_review.sh --fetch DUB_13 DUB_24 ...   # only pull CTs, don't open Slicer
#   scripts/slicer_review.sh --fetch all                 # every log's CT (~15 GB for 31 logs), 4 at a time
#   WOODSEG_RELEASE=data/release/final_labels_2026-11-26 scripts/slicer_review.sh DUB_36   # a release on the cluster only
#
# Without WOODSEG_RELEASE the newest release under data/release/ is used. CTs are ~500 MB each and cached in
# data/release_ct/. For all logs, with a panel, use scripts/slicer_all.sh (docs/SLICER.md).
set -euo pipefail

HOST="${WOODSEG_CLUSTER:-cluster.in.fit.cvut.cz}"
REMOTE="${WOODSEG_REMOTE_REPO:-wood-defect-seg}"
SLICER="${SLICER:-$HOME/.local/share/Slicer/Slicer}"
cd "$(dirname "$0")/.."
REL="${WOODSEG_RELEASE:-$(ls -d data/release/final_labels_* 2>/dev/null | sort | tail -1)}"
[ -n "$REL" ] || { echo "no release under data/release/: run scripts/slicer_all.sh --prepare first"; exit 1; }
CACHE="data/release_ct"

fetch() {  # prints the local CT path for case $1
  local c="$1" meta="$REL/provenance/$1/meta.json"
  if [ -f "$REL/gold/$c.seg.nrrd" ]; then
    echo "data/raw/images/${c}_0000.nii.gz"
    return
  fi
  if [ ! -f "$REL/logs/$c.seg.nrrd" ]; then  # a release that lives on the cluster only: pull this log's labels
    command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1 || true
    mkdir -p "$REL/logs" "$REL/provenance/$c"
    echo "pulling $REL/logs/$c.seg.nrrd ..." >&2
    scp -q "$HOST:$REMOTE/$REL/logs/$c.seg.nrrd" "$REL/logs/$c.seg.nrrd" || { echo "no case $c in $REL" >&2; exit 1; }
    scp -q "$HOST:$REMOTE/$REL/provenance/$c/meta.json" "$REL/provenance/$c/meta.json" || true
  fi
  local ct="$CACHE/${c}_0000.nii.gz"
  if [ ! -f "$ct" ]; then
    mkdir -p "$CACHE"
    command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1 || true
    local remote_ct
    remote_ct=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ct"])' "$meta")
    echo "pulling $remote_ct ..." >&2
    # a part file of its own: the Slicer browser may be copying the same CT
    scp -q -o BatchMode=yes -o ConnectTimeout=15 "$HOST:$REMOTE/$remote_ct" "$ct.review$$.part" \
      || { rm -f "$ct.review$$.part"; echo "pulling $c failed (VPN?)" >&2; return 1; }
    if [ -f "$ct" ]; then rm -f "$ct.review$$.part"; else mv "$ct.review$$.part" "$ct"; fi
  fi
  echo "$ct"
}

if [ "${1:-}" = "--fetch" ]; then
  shift
  if [ "${1:-}" = "all" ]; then
    # several copies at once: over the VPN one copy gets ~0.6 MB/s, and more copies add up
    export -f fetch; export HOST REMOTE REL CACHE
    ls "$REL"/logs/*.seg.nrrd | sed 's#.*/##; s#\.seg\.nrrd$##' \
      | xargs -P "${JOBS:-4}" -I{} bash -c 'fetch "$1" >/dev/null && echo "cached $1"' _ {}
    exit 0
  fi
  for c in "$@"; do fetch "$c" >/dev/null; echo "cached $c"; done
  exit 0
fi
[ $# -eq 1 ] || { sed -n '2,8p' "$0"; exit 1; }

c="$1"
ct=$(fetch "$c")
seg="$REL/logs/$c.seg.nrrd"
[ -f "$seg" ] || seg="$REL/gold/$c.seg.nrrd"
window=$(python3 -c 'import json,sys
try: print(json.load(open(sys.argv[1]))["window"])
except Exception: print(None)' "$REL/provenance/$c/meta.json")

# one line: Slicer rejects --python-code containing newlines
exec "$SLICER" --no-splash --python-code \
  "exec(open(r'$PWD/slicer/review_final.py').read()); review_final(r'$PWD/$ct', r'$PWD/$seg', $window)"
