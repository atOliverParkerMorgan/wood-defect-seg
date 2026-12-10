import json, numpy as np, nibabel as nib
from pathlib import Path
d = Path("data/annotation/cases/DUB_36"); meta = json.loads((d/"meta.json").read_text())
ct = nib.load(meta["ct"]).dataobj; lab = nib.load(str(d/"final/DUB_36.nii.gz")).dataobj
old = nib.load(str(Path.home()/"rv8/final_before/DUB_36.nii.gz")).dataobj
z0, cx, cy = 855, 409, 281
zs = [z0 + k for k in (-150, -100, -50, 0, 50, 100, 150)]
out = {}
for z in zs:
    out[f"ct{z}"] = np.asarray(ct[cx-60:cx+60, cy-60:cy+60, z]); out[f"l{z}"] = np.asarray(lab[cx-60:cx+60, cy-60:cy+60, z]); out[f"o{z}"] = np.asarray(old[cx-60:cx+60, cy-60:cy+60, z])
# along-log plane through the centre (x fixed)
out["rct"] = np.asarray(ct[cx, cy-60:cy+60, z0-250:z0+250]); out["rl"] = np.asarray(lab[cx, cy-60:cy+60, z0-250:z0+250]); out["ro"] = np.asarray(old[cx, cy-60:cy+60, z0-250:z0+250])
np.savez_compressed(Path.home()/"rv8/dump89.npz", **out)
