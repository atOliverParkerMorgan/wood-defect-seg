#!/bin/bash
# A second dataset id over the same data, for more folds than nnUNetv2_train_pretrained's 0-9: the raw folder is a
# symlink, the preprocessed folder links the source's data, fingerprint and gt_segmentations and holds its own
# dataset.json and ptPlans (dataset_name changed) and the "cvscale" splits of splits.py (0-4 CV grouped by stem,
# 5-9 scaling). Costs no disk. This is how Dataset015_WoodScale was made by hand on 2026-11-22.
#   bash alias.sh SRC_DID ALIAS_DID ALIAS_NAME CODE        (build.sh calls it with ALIAS_DID set)
set -euo pipefail
SRC=$1 DST=$2 DNAME=$3 CODE=$4
D=/home/morgaoli/wood-defect-seg/data
RAW=${nnUNet_raw:-$D/nnUNet_raw} PRE=${nnUNet_preprocessed:-$D/nnUNet_preprocessed}
S=$(cd "$PRE" && ls -d $(printf "Dataset%03d_*" "$SRC") | head -1)
N=$(printf "Dataset%03d_%s" "$DST" "$DNAME")
[ -n "$S" ] && [ -d "$PRE/$S" ] || { echo "no preprocessed dataset $SRC"; exit 1; }
for other in "$RAW"/$(printf "Dataset%03d_" "$DST")* "$PRE"/$(printf "Dataset%03d_" "$DST")*; do
  if [ -e "$other" ] && [ "$(basename "$other")" != "$N" ]; then echo "dataset id $DST is taken by $other"; exit 1; fi
done
rm -rf "${RAW:?}/$N" "${PRE:?}/$N"
ln -s "$RAW/$S" "$RAW/$N"
mkdir -p "$PRE/$N"
for f in "$PRE/$S"/*; do
  b=$(basename "$f")
  case "$b" in
    dataset.json|splits_final.json|*Plans*.json|provenance.json) ;;
    *) ln -s "$f" "$PRE/$N/$b" ;;
  esac
done
python3 - "$PRE/$S" "$PRE/$N" "$N" <<'EOF'
import json, sys
from pathlib import Path
src, dst, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
for p in [src / "dataset.json", *src.glob("*Plans*.json")]:
    d = json.loads(p.read_text())
    if "dataset_name" in d:
        d["dataset_name"] = name
    (dst / p.name).write_text(json.dumps(d, indent=4))
if (src / "provenance.json").exists():
    d = json.loads((src / "provenance.json").read_text())
    d["alias_of"] = src.name
    (dst / "provenance.json").write_text(json.dumps(d, indent=1))
EOF
python3 "$CODE/scripts/release_v1/phase1/splits.py" "$RAW/$N" "$PRE/$N/splits_final.json" --layout cvscale
echo "alias $N -> $S"
