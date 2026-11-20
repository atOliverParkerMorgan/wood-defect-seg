"""Per new bark/wood area pin: the polar frame of its slice (as bark-refine builds it) with the CT (slab-averaged),
the released labels, the refined layer and the user's area unwrapped, over the columns the area covers +-60.
python bark_polar.py OUT_DIR CASE [CASE...] -> OUT_DIR/<case>_<n>.npz"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from wood_seg.annotation import pins as pm
from wood_seg.annotation.bark import refine as rf
from wood_seg.annotation.bark.layer import OUTSIDE, UNTOUCHED

REL = Path("data/release/final_labels_2026-10-27/logs")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
P = [p for p in json.load(open("data/annotation/human_review2/pins_2026-10-28.json"))["pins"]
     if p.get("release") == "2026-10-27" and p.get("target") in ("Bark", "Healthy wood") and p["view"] == "x"]
for case in sys.argv[2:]:
    ps = [p for p in P if p["case"] == case]
    if not ps: continue
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ct = np.asanyarray(nib.load(meta["ct"]).dataobj)
    lab = np.asanyarray(nib.load(str(REL / f"{case}.nii.gz")).dataobj)
    lay = np.asanyarray(nib.load(str(rf.layer_path(d / "bark"))).dataobj)
    sp = [float(z) for k, z in enumerate(meta["zooms"]) if k != 2]
    n = ct.shape[2]
    for p in ps:
        z = int(p["z"])
        slab = np.mean([np.asarray(ct[:, :, k], np.float32) for k in range(max(z - rf.SLAB, 0), min(z + rf.SLAB + 1, n))], axis=0)
        one = np.asarray(ct[:, :, z], np.float32)
        L2 = np.asarray(lay[:, :, z], np.uint8)
        fr = rf.polar_frame((L2 != OUTSIDE) & (L2 != UNTOUCHED), sp)
        if fr is None: continue
        c, th, rs = fr
        A = np.zeros(L2.shape, np.uint8)
        for t in (pm.parts(p) or []):
            xs, ys = pm.area(t["pts"]) if t.get("fill") else (np.array([q[0] for q in t["pts"]]), np.array([q[1] for q in t["pts"]]))
            ok = (xs >= 0) & (ys >= 0) & (xs < A.shape[0]) & (ys < A.shape[1])
            A[xs[ok], ys[ok]] = 2 if t.get("fill") else 1
        if not A.any():
            A[int(p["x"]), int(p["y"])] = 1
        dep, Pc = rf.unwrap(slab, c, th, rs, sp)
        _, P1 = rf.unwrap(one, c, th, rs, sp)
        _, Pl = rf.unwrap(np.asarray(lab[:, :, z], np.uint8), c, th, rs, sp, order=0)
        _, Py = rf.unwrap(L2, c, th, rs, sp, order=0)
        _, Pa = rf.unwrap(A, c, th, rs, sp, order=0)
        cols = np.flatnonzero(Pa.any(axis=0))
        if not cols.size: continue
        # the covered columns may wrap around 0
        j0 = cols[np.argmax(np.diff(np.r_[cols, cols[0] + rf.N_THETA]))] if cols.size > 1 else cols[0]
        span = np.sort((cols - (cols.max() if cols.max() - cols.min() < rf.N_THETA / 2 else 0)))
        idx = np.arange(cols.min() - 60, cols.max() + 61) % rf.N_THETA if cols.max() - cols.min() < rf.N_THETA / 2 else \
            np.arange(0, rf.N_THETA)
        np.savez_compressed(out / f"{case}_{p['n']}.npz", dep=dep, ct=Pc[:, idx], ct1=P1[:, idx], lab=np.rint(Pl[:, idx]).astype(np.uint8),
                            lay=np.rint(Py[:, idx]).astype(np.uint8), area=np.rint(Pa[:, idx]).astype(np.uint8), cols=idx,
                            target=p["target"], n=p["n"], z=z, frame=p["frame"], comment=p.get("comment", ""), window=np.array(meta["window"]))
    print(case, len(ps), flush=True)
