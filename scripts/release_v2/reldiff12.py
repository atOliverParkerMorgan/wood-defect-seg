"""Voxels changed from release 2026-12-02 (v1.0) to 2026-12-18 and 2026-12-18b, over the 31 logs: litres and share of the material (classes 1-6)."""
import json, os, numpy as np, nibabel as nib
from concurrent.futures import ProcessPoolExecutor
R = os.path.expanduser("~/wood-defect-seg/data/release")
A, Bs = "final_labels_2026-12-02", ["final_labels_2026-12-18", "final_labels_2026-12-18b"]
logs = sorted(f[:-7] for f in os.listdir(f"{R}/{A}/logs") if f.endswith(".nii.gz"))
def one(log):
    im = nib.load(f"{R}/{A}/logs/{log}.nii.gz"); a = np.asarray(im.dataobj, dtype=np.uint8)
    vl = float(np.prod(im.header.get_zooms()[:3])) / 1e6
    o = {"log": log, "voxel_l": vl, "material": int(np.isin(a, [1,2,3,4,5,6]).sum())}
    for b in Bs:
        c = np.asarray(nib.load(f"{R}/{b}/logs/{log}.nii.gz").dataobj, dtype=np.uint8)
        if c.shape != a.shape: o[b] = None; continue
        m = a != c
        o[b] = {"changed": int(m.sum()), "matrix": np.bincount(a[m].astype(np.int32)*8 + c[m], minlength=64).reshape(8,8).tolist()}
    return o
with ProcessPoolExecutor(4) as ex: res = list(ex.map(one, logs))
json.dump(res, open(os.path.expanduser("~/v2/reldiff12.json"), "w"))
mat = sum(r["material"] * r["voxel_l"] for r in res)
for b in Bs:
    ch = sum(r[b]["changed"] * r["voxel_l"] for r in res if r[b]); bad = [r["log"] for r in res if not r[b]]
    print(b, f"changed {ch:.2f} L of {mat:.1f} L material = {100*ch/mat:.2f} %", "shape changed:", bad)
    top = sorted(((r[b]["changed"]*r["voxel_l"], r["log"]) for r in res if r[b]), reverse=True)[:5]
    print("  top:", ", ".join(f"{l} {v:.2f} L" for v, l in top))
