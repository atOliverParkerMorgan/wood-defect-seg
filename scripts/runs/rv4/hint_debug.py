"""Why a slice's bark hints did not take: python hint_debug.py CASE Z. Runs refine_slice on Z with and without the
hints and prints, over the columns the hints cover, the line (mm), has, the surface and each hint's depth range."""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from wood_seg.annotation import pins as pm
from wood_seg.annotation.bark import refine as rf
from wood_seg.annotation.bark.surface import air_threshold

case, z = sys.argv[1], int(sys.argv[2])
d = Path("data/annotation/cases") / case
meta = json.loads((d / "meta.json").read_text())
cti = nib.load(meta["ct"]).dataobj
n = cti.shape[2]
lay = nib.load(str(d / "bark" / "layer.nii.gz")).dataobj
ref = nib.load(str(d / "bark" / "layer_refined.nii.gz")).dataobj
sp = [float(q) for k, q in enumerate(meta["zooms"]) if k != 2]
slab = np.mean([np.asarray(cti[:, :, k], np.float32) for k in range(max(z - rf.SLAB, 0), min(z + rf.SLAB + 1, n))], 0)
L = np.asarray(lay[:, :, z], np.uint8)
R = np.asarray(ref[:, :, z], np.uint8)
half = pm.reach(d, n)
H = pm.layer_hints(case, half, n).get(z, [])
print("half", half, "hints on z", len(H), [(int(T), f, len(xs)) for T, f, xs, ys in H])
hz = []
for T, fill, xs, ys in H:
    m = np.zeros(L.shape, bool); ok = (xs >= 0) & (ys >= 0) & (xs < m.shape[0]) & (ys < m.shape[1]); m[xs[ok], ys[ok]] = True
    hz.append((T, fill, m))
thr = float(air_threshold(np.asarray(cti[:, :, max(z - 40, 0):z + 40], np.float32)))
a = rf.refine_slice(slab, L, sp, thr, case in rf.DARK_BAND, None, stripe=rf.read_stripe(case), hints=hz)
b = rf.refine_slice(slab, L, sp, thr, case in rf.DARK_BAND, None, stripe=rf.read_stripe(case), hints=())
c, th, rs = a["c"], a["th"], a["rs"]
dep, P = rf.unwrap(slab, c, th, rs, sp)
_, RL = rf.unwrap(R, c, th, rs, sp, order=0)
print("stats with", a["stats"], "\nstats without", b["stats"])
cover = np.zeros(rf.N_THETA, bool)
pol = []
for T, fill, m in hz:
    _, A = rf.unwrap(m.astype(np.uint8), c, th, rs, sp, order=0); A = A > 0
    pol.append((T, fill, A)); cover |= A.any(0)
cols = np.flatnonzero(cover)
print("columns", cols.min() if cols.size else None, cols.max() if cols.size else None, len(cols))
for j in cols[::3]:
    rr = [f"{'W' if T == pm.WOOD else 'B'}{'f' if f else 'l'}:{dep[np.flatnonzero(A[:, j])[0]]:.1f}-{dep[np.flatnonzero(A[:, j])[-1]]:.1f}"
          for T, f, A in pol if A[:, j].any()]
    rb = np.flatnonzero(np.rint(RL[:, j]) == 2)
    print(j, f"with {a['line'][j]:.2f}", f"without {b['line'][j]:.2f}", "refined-bark-rows", (f"{dep[rb[0]]:.1f}-{dep[rb[-1]]:.1f}" if rb.size else "none"), " ".join(rr))
