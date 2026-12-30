#!/bin/bash
# Round 13: rebuild every log from its base + all final-stage edits shipped in $R/code (default ~/r13), and compare voxel by voxel with the reviewed state ($O/after).
#SBATCH --job-name=r13-rebuild
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1; cd ~/wood-defect-seg; export PY=$(poetry env info -p)/bin/python R=${R:-$HOME/r13}; export EDITS_ROOT=$R/code W=$R/after O=${O:-$HOME/r13/final}; mkdir -p $W
one() { c=$1; L=$HOME/rv15/r12lab/$c.nii.gz; [ -f $L ] && export LABELS=$L; $PY ~/rv15/r12/after.py $c $W > /dev/null && $PY - $c <<'P'
import json, os, sys, numpy as np, nibabel as nib
c, W, O = sys.argv[1], os.environ["W"], os.environ["O"]; a, b = (np.asarray(nib.load(f).dataobj) for f in (f"{W}/{c}.nii.gz", f"{O}/after/{c}.nii.gz"))
e = [r for r in json.load(open(f"{W}/{c}_edits.json"))["edits"] if str(r["id"]).startswith(os.environ.get("TAG", "c13"))]
print("SAME" if a.shape == b.shape and (a == b).all() else f"DIFFERENT {int((a != b).sum())}", c, [(r["id"].split("-")[-1], r["voxels"], r["stale"]) for r in e], flush=True)
P
}
export -f one; ls $O/after | grep -o "DUB_[0-9]*" | sort -Vu | xargs -P 20 -I{} bash -c 'one {}'
echo "== done $(date)"
