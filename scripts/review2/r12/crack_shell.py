"""Crack voxels in the outer shell (0.5-35 mm under the outline) of a log: python crack_shell.py CASE [labels.npy] -> npy/CASE_cshell.npy (uint8 1)"""
import sys, json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
R = Path(__file__).resolve().parents[1]
case = sys.argv[1]
sp = json.load(open(R / "npy" / f"{case}_meta.json"))["sp"][0]
ct = np.load(R / "npy" / f"{case}_ct.npy", mmap_mode="r")
lab = np.load(sys.argv[2] if len(sys.argv) > 2 else R / "npy" / f"{case}_lab.npy", mmap_mode="r")
out = np.lib.format.open_memmap(R / "npy" / f"{case}_cshell.npy", mode="w+", dtype=np.uint8, shape=lab.shape)
for z in range(lab.shape[2]):
    l2 = np.asarray(lab[:, :, z])
    cr = l2 == 5
    if not cr.any():
        continue
    log = ndi.binary_fill_holes(ndi.binary_closing(np.asarray(ct[:, :, z]) > -628, iterations=3))
    d = ndi.distance_transform_edt(log) * sp
    out[:, :, z] = cr & (d > 0.5) & (d < 35.0)
out.flush(); print("ok", int(np.count_nonzero(out)))
