"""At listed points: final label, CT, the log mask and the local hull the crack rule uses; whether the point is air.
python mouth_diag.py CASE Z X,Y [X,Y...]"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from wood_seg.annotation import background, pins as P
case, z = sys.argv[1], int(sys.argv[2])
pts = [tuple(map(int, a.split(","))) for a in sys.argv[3:]]
d = Path("data/annotation/cases") / case
meta = json.load(open(d / "meta.json"))
ctv = nib.load(meta["ct"]).dataobj
ct = np.asarray(ctv[:, :, z], np.float32)
lab = np.asarray(nib.load(str(d / "final" / f"{case}.nii.gz")).dataobj[:, :, z])
thr = background.air_threshold(np.asarray(ctv[:, :, max(z - 40, 0):z + 40]))
sp = np.array(meta["zooms"][:2], float)
one = background.log_slice(ct > thr, sp)
log = one[0]
print(case, z, "thr", thr, "zooms", meta["zooms"])
for x, y in pts:
    r = int(round(P.R_CRACK_MM / sp[0]))
    sl = (slice(max(x - r, 0), x + r + 1), slice(max(y - r, 0), y + r + 1))
    h = P._hull(log[sl][..., None], 2)[..., 0]
    print((x, y), "lab", lab[x, y], "ct", ct[x, y], "log", log[x, y], "hull", h[x - sl[0].start, y - sl[1].start],
          "log in window", int(log[sl].sum()), "of", log[sl].size)
