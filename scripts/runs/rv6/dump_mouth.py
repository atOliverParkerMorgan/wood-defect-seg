"""Dump full slices (ct, final labels, the log mask background.apply gives crack_mouths) for prototyping the mouth's
lip line. python dump_mouth.py OUT CASE z1,z2,..."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/morgaoli/rv6/code/src")
from wood_seg.annotation import background, volumes
from wood_seg.annotation.bark.pipeline import slice_of
out, case, zs = Path(sys.argv[1]), sys.argv[2], [int(z) for z in sys.argv[3].split(",")]
d = Path("/home/morgaoli/wood-defect-seg/data/annotation/cases") / case
meta = json.loads((d / "meta.json").read_text())
root = Path("/home/morgaoli/wood-defect-seg")
ct = volumes.load(root / meta["ct"], np.float32).data
lab = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
axis, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
thr = float(background.air_threshold(ct))
log = background.log_masks(ct, axis, zooms, thr)[0]
for z in zs:
    np.savez_compressed(out / f"{case}_z{z:04d}.npz", ct=np.array(slice_of(ct, axis, z), np.float32),
                        lab=np.array(slice_of(lab, axis, z)), ins=np.array(slice_of(log, axis, z)),
                        thr=thr, sp=[z_ for i, z_ in enumerate(zooms) if i != axis])
    print(case, z, flush=True)
