"""Dump given slices (CT, labels, layer, and CVAT for gold) to ~/final_run/dumps/<name>_<z>.npz.
python dump_slices.py <log|gold:part> z1 z2 ..."""
import json, sys
from pathlib import Path
import numpy as np
from wood_seg.annotation import volumes
from wood_seg.annotation.bark.pipeline import slice_of
OUT = Path.home() / "final_run" / "dumps"; OUT.mkdir(parents=True, exist_ok=True)
name, zs = sys.argv[1], [int(z) for z in sys.argv[2:]]
if name.startswith("gold:"):
    part = name[5:]
    ct = volumes.load(f"data/raw/images/{part}_0000.nii.gz")
    vols = {"lab": f"data/raw/labels_bark_v2/{part}.nii.gz", "cvat": f"data/raw/labels/{part}.nii.gz",
            "layer": f"data/annotation/gold_bark/{part}/bark/layer.nii.gz"}
    axis = volumes.infer_log_axis(ct.data.shape, ct.zooms); tag = part
else:
    d = Path("data/annotation/cases") / name; meta = json.loads((d / "meta.json").read_text())
    ct = volumes.load(meta["ct"]); axis = int(meta["axis"]); tag = name
    vols = {"lab": d / "final" / f"{name}.nii.gz", "layer": d / "bark" / "layer.nii.gz", "v0": meta["voters"][0], "v1": meta["voters"][1]}
loaded = {k: volumes.load(p, np.uint8).data for k, p in vols.items()}
for z in zs:
    out = {"ct": np.asarray(slice_of(ct.data, axis, z)).astype(np.int16)}
    out.update({k: np.asarray(slice_of(v, axis, z)) for k, v in loaded.items()})
    np.savez_compressed(OUT / f"{tag}_{z}.npz", **out)
print("ok", tag, zs)
