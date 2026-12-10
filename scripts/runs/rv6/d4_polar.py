"""DUB_4 (or CASE): per page frame, the polar frame (as bark-refine builds it) with CT slab, single slice, release
labels, refined layer and the user's drawings of all rounds (class+1 for areas, class+11 for lines).
python d4_polar.py OUT CASE RELEASE_DIR PINS_JSON"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from wood_seg.annotation import pins as pm
from wood_seg.annotation.bark import refine as rf
from wood_seg.annotation.bark.layer import OUTSIDE, UNTOUCHED
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
case, rel = sys.argv[2], Path(sys.argv[3])
P = [p for p in json.load(open(sys.argv[4]))["pins"] if p["case"] == case and p.get("target") and p["view"] == "x"]
d = Path("data/annotation/cases") / case
meta = json.loads((d / "meta.json").read_text())
ct = np.asanyarray(nib.load(meta["ct"]).dataobj)
lab = np.asanyarray(nib.load(str(rel / f"{case}.nii.gz")).dataobj)
lay = np.asanyarray(nib.load(str(rf.layer_path(d / "bark"))).dataobj)
sp = [float(z) for k, z in enumerate(meta["zooms"]) if k != 2]
n = ct.shape[2]
zs = sorted(set([int(z) for z in sys.argv[5].split(",")])) if len(sys.argv) > 5 else sorted({int(p["z"]) for p in P})
for z in zs:
    slab = np.mean([np.asarray(ct[:, :, k], np.float32) for k in range(max(z - rf.SLAB, 0), min(z + rf.SLAB + 1, n))], axis=0)
    one = np.asarray(ct[:, :, z], np.float32)
    L2 = np.asarray(lay[:, :, z], np.uint8)
    fr = rf.polar_frame((L2 != OUTSIDE) & (L2 != UNTOUCHED), sp)
    if fr is None: continue
    c, th, rs = fr
    A = np.zeros(L2.shape, np.uint8)
    for p in sorted([p for p in P if int(p["z"]) == z], key=lambda p: p.get("created_at", "")):
        k = pm.NAMES[p["target"]]
        for t in (pm.parts(p) or []):
            if t.get("fill"):
                xs, ys = pm.area(t["pts"]); v = k + 1
            else:
                xs, ys = np.array([q[0] for q in t["pts"]]), np.array([q[1] for q in t["pts"]]); v = k + 11
            ok = (xs >= 0) & (ys >= 0) & (xs < A.shape[0]) & (ys < A.shape[1])
            A[xs[ok], ys[ok]] = v
        if not pm.parts(p):
            A[int(p["x"]), int(p["y"])] = k + 21
    dep, Pc = rf.unwrap(slab, c, th, rs, sp)
    _, P1 = rf.unwrap(one, c, th, rs, sp)
    _, Pl = rf.unwrap(np.asarray(lab[:, :, z], np.uint8), c, th, rs, sp, order=0)
    _, Py = rf.unwrap(L2, c, th, rs, sp, order=0)
    _, Pa = rf.unwrap(A, c, th, rs, sp, order=0)
    np.savez_compressed(out / f"{case}_z{z:04d}.npz", dep=dep, rs=rs, c=c, ct=Pc.astype(np.float32), ct1=P1.astype(np.float32),
                        lab=np.rint(Pl).astype(np.uint8), lay=np.rint(Py).astype(np.uint8), area=np.rint(Pa).astype(np.uint8),
                        z=z, window=np.array(meta["window"]), sp=np.array(sp))
    print(case, z, flush=True)
