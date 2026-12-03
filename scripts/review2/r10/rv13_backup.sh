#!/bin/bash
# Round 10 (2026-12-02): back up a log's state once, before anything rewrites it (final labels, refined bark layer,
# the step documents). The release of 2026-12-01 is the reference for the diffs; this keeps the case folder's own state
# (DUB_18's case folder had the bark_split rebuild of 2026-11-30, not released).
set -uo pipefail
cd ~/wood-defect-seg
case=$1; d=data/annotation/cases/$case; bk=~/rv13/final_before; mkdir -p $bk
[ -e $bk/$case.nii.gz ] && { echo "have backup $case"; exit 0; }
for f in meta.json background.json pins.json; do [ -e $d/$f ] && cp -p $d/$f $bk/$case.$f; done
cp -p $d/final/provenance.json $bk/$case.provenance.json
[ -e $d/knot/applied.json ] && cp -p $d/knot/applied.json $bk/$case.knot_applied.json
for f in layer_refined.nii.gz refine.json; do [ -e $d/bark/$f ] && cp -p $d/bark/$f $bk/$case.bark.$f; done
cp -p $d/final/$case.nii.gz $bk/$case.nii.gz.tmp && mv $bk/$case.nii.gz.tmp $bk/$case.nii.gz
echo "backed up $case"
