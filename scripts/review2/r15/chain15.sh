#!/bin/bash
# Round 15, all logs: the round's edits on the last state, flicker last, then the checks. IN=<state> E="<edit dirs/patterns, in order>" O=<out> sbatch chain15.sh
# BASE=<state the difference and "last state" refer to>. E entries: a folder and a suffix, e.g. "fix2:_1gall slab:_slab hand:_hand fix2:_2mouth" -> ~/r15/<folder>/<log><suffix>.npz
#SBATCH --job-name=r15-chain
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r15/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg; cd ~/wood-defect-seg; export PY=$(poetry env info -p)/bin/python T=~/r13 IN=${IN:-$HOME/r14b/after} BASE=${BASE:-$HOME/r14b/after} E O; mkdir -p $O/{mid,after,flicker,faces,all,bm}
one(){ c=$1; f=""; for e in $E; do f="$f $HOME/r15/${e%%:*}/$c${e##*:}.npz"; done
 $PY $T/merge13.py $IN/$c.nii.gz $O/mid/$c.nii.gz $f && LABELS=$O/mid/$c.nii.gz $PY ~/rv15/r12/flicker.py $c $O/flicker > /dev/null && $PY $T/merge13.py $O/mid/$c.nii.gz $O/after/$c.nii.gz $O/flicker/$c.npz || { echo FAILED $c; return; }
 LABELS=$O/after/$c.nii.gz $PY $T/faces13.py $c $O/faces > /dev/null; LABELS=$O/after/$c.nii.gz $PY ~/r15/barkmap15.py $c $O/bm > /dev/null; LABELS=x $PY ~/r14/pins_held.py $T/pins data/release/final_labels_2026-12-02/logs $O/after $c; LABELS=x $PY ~/r14/pins_held.py $T/pins $BASE $O/after $c | sed 's/^/vs last state: /'
 $PY - $c <<'P'
import os, sys, json, numpy as np, nibabel as nib
from collections import Counter
c, I, O = sys.argv[1], os.environ["BASE"], os.environ["O"]; im = nib.load(f"{I}/{c}.nii.gz"); a, b = np.asarray(im.dataobj).astype(np.uint8), np.asarray(nib.load(f"{O}/after/{c}.nii.gz").dataobj).astype(np.uint8); x, y, z = np.nonzero(a != b); mm = float(np.prod(im.header.get_zooms()[:3])) / 1000
np.savez_compressed(f"{O}/all/{c}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=b[x, y, z], was=a[x, y, z])
n = Counter(zip(a[x, y, z].tolist(), b[x, y, z].tolist())); f = f"{O}/faces/{c}_faces.json"; k = Counter(q["cls"] for q in json.load(open(f))) if os.path.exists(f) else {}
print("OK", c, "cm3", {f"{p}>{q}": round(v * mm, 2) for (p, q), v in n.most_common(12)}, "faces", dict(k), flush=True)
P
}
export -f one; echo ${CASES:-$(ls data/annotation/cases | grep DUB_ | sort -V)} | tr ' ' '\n' | xargs -P 16 -I{} bash -c 'one {}'
echo "== done $(date)"
