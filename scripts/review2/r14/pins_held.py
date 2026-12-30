"""Which of the author's points hold their class (within 2 mm in the section, one slice along the log) in one label set and not in a later one.
python pins_held.py PINS_DIR BEFORE_DIR AFTER_DIR CASE   -> one JSON line a log. Run it for every new round: `lost` places need a look before a release."""
import json, sys
from pathlib import Path
import numpy as np
def held(lab, sp, pts):
    r = [max(1, int(2 / s)) for s in sp[:2]]; ok, ig = np.zeros(len(pts), bool), np.zeros(len(pts), bool)
    for i, (x, y, z, k) in enumerate(pts):
        b = lab[max(x - r[0], 0):x + r[0] + 1, max(y - r[1], 0):y + r[1] + 1, max(z - 1, 0):z + 2]; ok[i], ig[i] = (b == k).any(), (b == 7).any()
    return ok, ig
def lost(before, after, sp, pts):
    a, _ = held(before, sp, pts); b, ig = held(after, sp, pts); return a & ~b & ~ig, a, b
if __name__ == "__main__":
    import nibabel as nib
    pins, A, B, c = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]; P = np.unique(np.load(pins / f"{c}.npz")["p"], axis=0)
    if not len(P): sys.exit()
    ia, ib = nib.load(str(A / f"{c}.nii.gz")), nib.load(str(B / f"{c}.nii.gz")); L, a, b = lost(np.asarray(ia.dataobj).astype(np.uint8), np.asarray(ib.dataobj).astype(np.uint8), ib.header.get_zooms()[:3], P); q = []
    for k, z in sorted({(int(p[3]), int(p[2])) for p in P[L]}):
        s = P[L & (P[:, 3] == k) & (P[:, 2] == z)]
        if len(s) >= 3: q.append([k, z, int(s[:, 0].mean()), int(s[:, 1].mean()), len(s)])
    print(json.dumps(dict(case=c, points=len(P), before=int(a.sum()), after=int(b.sum()), lost=int(L.sum()), defects=int((L & np.isin(P[:, 3], (2, 3, 5, 6))).sum()), places=sorted(q, key=lambda t: -t[4]))))
