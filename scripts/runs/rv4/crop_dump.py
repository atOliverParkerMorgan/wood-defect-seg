"""Slices for a close look: python crop_dump.py OUT CASE Z [Z...] -> OUT/<case>_z<z>.npz with the CT, the 2026-10-27
labels, the rebuilt labels, the bark layer and the refined layer (whole slices, axis 2 = along the log)."""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib

out, case, zs = Path(sys.argv[1]), sys.argv[2], [int(z) for z in sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
d = Path("data/annotation/cases") / case
meta = json.load(open(d / "meta.json"))
src = {"ct": Path(meta["ct"]), "new": d / "final" / f"{case}.nii.gz", "old": Path.home() / "rv4/final_before" / f"{case}.nii.gz",
       "layer": d / "bark" / "layer.nii.gz", "refined": d / "bark" / "layer_refined.nii.gz"}
objs = {k: nib.load(str(p)).dataobj for k, p in src.items()}
for z in zs:
    np.savez_compressed(out / f"{case}_z{z}.npz", **{k: np.asarray(o[:, :, z]) for k, o in objs.items()})
    print(case, z, flush=True)
