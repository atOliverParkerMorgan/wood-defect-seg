#!/bin/bash
# Open a proposed label change in 3D Slicer: the CT, the release's labels and the proposal's changes on top.
#
#   scripts/slicer_proposal.sh DUB_18                    # the bark-split proposal of the 2026-11-26 release
#   PROPOSAL=bark_split RELEASE_ID=2026-11-26 scripts/slicer_proposal.sh DUB_18
#
# Data (CT, release labels, change map) is pulled from the cluster on first use into the data repo
# (WOODSEG_DATA_REPO, default ~/wood-defect-seg), next to what scripts/slicer_review.sh caches there.
set -euo pipefail

c="${1:?usage: scripts/slicer_proposal.sh CASE}"
HOST="${WOODSEG_CLUSTER:-cluster.in.fit.cvut.cz}"
REMOTE="${WOODSEG_REMOTE_REPO:-wood-defect-seg}"
SLICER="${SLICER:-$HOME/.local/share/Slicer/Slicer}"
RID="${RELEASE_ID:-2026-11-26}"
PROP="${PROPOSAL:-bark_split}"
DATA="${WOODSEG_DATA_REPO:-$HOME/wood-defect-seg}"
CODE="$(cd "$(dirname "$0")/.." && pwd)"
REL="data/release/final_labels_$RID"
PDIR="data/derived/proposals/$RID/$PROP"
cd "$DATA"

pull() {  # pull remote file $1 to the same path here, once
  [ -f "$1" ] && return
  command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1 || true
  mkdir -p "$(dirname "$1")"
  echo "pulling $1 ..." >&2
  scp -q "$HOST:$REMOTE/$1" "$1.part" && mv "$1.part" "$1"
}
pull "$REL/logs/$c.seg.nrrd"
pull "$REL/provenance/$c/meta.json"
pull "$PDIR/${c}_changes.nii.gz"
ct="data/release_ct/${c}_0000.nii.gz"
if [ ! -f "$ct" ]; then
  remote_ct=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ct"])' "$REL/provenance/$c/meta.json")
  mkdir -p data/release_ct
  echo "pulling $remote_ct (~500 MB) ..." >&2
  scp -q "$HOST:$REMOTE/$remote_ct" "$ct.part" && mv "$ct.part" "$ct"
fi
window=$(python3 -c 'import json,sys
try: print(json.load(open(sys.argv[1]))["window"])
except Exception: print(None)' "$REL/provenance/$c/meta.json")

# one line: Slicer rejects --python-code containing newlines
exec "$SLICER" --no-splash --python-code \
  "exec(open(r'$CODE/slicer/compare_proposal.py').read()); compare_proposal(r'$PWD/$ct', r'$PWD/$REL/logs/$c.seg.nrrd', r'$PWD/$PDIR/${c}_changes.nii.gz', $window)"
