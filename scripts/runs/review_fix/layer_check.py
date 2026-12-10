"""Changes 2026-10-13 -> new, split by the bark layer's code (0 outside, 1 wood, 2 bark, 3 untouched).
python layer_check.py <log index> -> ~/review_fix/qa/<log>.layer.json"""
import json, os, sys
from pathlib import Path
import numpy as np, nibabel as nib
r = "data/annotation/cases"
c = sorted(d for d in os.listdir(r) if os.path.exists(f"{r}/{d}/meta.json"))[int(sys.argv[1])]
lay = np.asarray(nib.load(f"{r}/{c}/bark/layer.nii.gz").dataobj, np.uint8)
new = np.asarray(nib.load(f"{r}/{c}/final/{c}.nii.gz").dataobj, np.uint8)
old = np.asarray(nib.load(str(Path.home() / "review_fix/final_before" / f"{c}.nii.gz")).dataobj, np.uint8)
z = nib.load(f"{r}/{c}/final/{c}.nii.gz").header.get_zooms(); vox = float(np.prod(z[:3])) / 1e3
ch = old != new
doc = {"case": c}
for code in (0, 1, 2, 3):
    m = ch & (lay == code)
    if m.any():
        p, n = np.unique(np.stack([old[m], new[m]]), axis=1, return_counts=True)
        doc[str(code)] = {f"{a}->{b}": round(int(k) * vox, 2) for a, b, k in zip(p[0], p[1], n)}
(Path.home() / "review_fix/qa" / f"{c}.layer.json").write_text(json.dumps(doc))
print(json.dumps(doc), flush=True)
