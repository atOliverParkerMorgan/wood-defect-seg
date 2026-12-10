"""Where the insect voxels added since 2026-10-26 lie: new objects or a rim on old galleries, depth under the surface."""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
H = Path.home() / "rv3"
for case in sys.argv[1:]:
    d = Path("data/annotation/cases") / case
    img = nib.load(str(d / "final" / f"{case}.nii.gz"))
    after = np.asarray(img.dataobj, np.uint8)
    before = np.asarray(nib.load(str(H / "final_before" / f"{case}.nii.gz")).dataobj, np.uint8)
    z = img.header.get_zooms()[:3]
    m = (before == 1) & (after == 6)
    old = before == 6
    rim = m & ndi.binary_dilation(old, iterations=1)
    rim2 = m & ndi.binary_dilation(old, iterations=3)
    lab, n = ndi.label(m, np.ones((3, 3, 3)))
    sz = np.bincount(lab.ravel())[1:]
    touch = np.unique(lab[ndi.binary_dilation(old) & m])
    out = after == 0
    dist = ndi.distance_transform_edt(~out, sampling=z)
    dep = dist[m]
    keep = after != 7
    print(json.dumps({"case": case, "vox_mm3": float(np.prod(z)), "added_from_wood": int(m.sum()),
          "within1_of_old_insect": int(rim.sum()), "within3_of_old_insect": int(rim2.sum()),
          "objects": int(n), "objects_touching_old": int(len(touch) - (0 in touch)),
          "size_pct": [int(x) for x in np.percentile(sz, [50, 90, 99, 100])] if n else [],
          "depth_mm_pct": [round(float(x), 1) for x in np.percentile(dep, [10, 50, 90])] if m.any() else [],
          "old_insect": int(old.sum()), "new_insect": int((after == 6).sum())}), flush=True)
