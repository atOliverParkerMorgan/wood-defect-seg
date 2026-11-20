"""How thick are the bark<->wood changes between the 2026-10-27 release and round 3? Per log: cm3 changed, and the part
that survives one / two in-plane erosions (a change at least 3 / 5 voxels thick = the line moved, not 1-voxel jitter)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from wood_seg.annotation import volumes

case = sys.argv[1]
d = Path("data/annotation/cases") / case
a = volumes.load(Path.home() / "rv4/final_before" / f"{case}.nii.gz", np.uint8)
b = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8)
vox = float(np.prod(a.zooms)) / 1e3
st = np.zeros((3, 3, 3), bool); st[1, :, 1] = st[:, 1, 1] = True      # in-plane cross; axis 2 runs along the log
out = {"case": case}
for name, m in (("to_bark", (a.data == 1) & (b.data == 4)), ("to_wood", (a.data == 4) & (b.data == 1))):
    e1 = ndi.binary_erosion(m, st); e2 = ndi.binary_erosion(e1, st)
    out[name] = [round(m.sum() * vox, 1), round(e1.sum() * vox, 1), round(e2.sum() * vox, 1)]
    if e2.any():                                                        # where the thick changes are, by slice
        z = np.nonzero(e2.any(axis=(0, 1)))[0]
        out[name + "_z"] = [int(z.min()), int(z.max()), int(len(z))]
print(json.dumps(out))
