"""Isolated small pieces of a class (26-connected, under MAX_MM3, touching no other piece of the class): count, volume,
and a sample with point, voxels, extent along the log, CT median and the labels around, for crops.

    python specks.py LABELS.nii.gz CASE CLASS [MAX_MM3] [N]       (cwd: the data repo; compute node)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes

NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect", "Ignore"]


def main(path, case, k, max_mm3=5.0, n=12):
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
    v = volumes.load(path, np.uint8)
    L = v.data
    ct = volumes.load(meta["ct"]).data
    vox = float(np.prod(v.zooms))
    lab, m = ndi.label(L == k, np.ones((3, 3, 3), bool))
    sizes = np.bincount(lab.ravel(), minlength=m + 1) * vox
    small = np.flatnonzero((sizes < max_mm3) & (np.arange(m + 1) > 0))
    print(json.dumps({"case": case, "class": NAMES[k], "pieces": int(m), "small": int(small.size),
                      "small_mm3": round(float(sizes[small].sum()), 1)}))
    rng = np.random.default_rng(0)
    objs = ndi.find_objects(lab)
    for i in rng.choice(small, size=min(n, small.size), replace=False):
        o = objs[i - 1]
        oo = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in o)
        mm = lab[oo] == i
        pts = np.argwhere(mm) + [s.start for s in oo]
        ring = ndi.binary_dilation(mm, np.ones((3, 3, 3), bool)) & ~mm
        around = np.bincount(L[oo][ring], minlength=8)
        print(json.dumps({"point": [int(q) for q in pts[len(pts) // 2]], "vox": int(mm.sum()),
                          "along_z": int(o[2].stop - o[2].start), "ct_median": round(float(np.median(np.asarray(ct[oo], np.float32)[mm]))),
                          "around": {NAMES[j]: int(around[j]) for j in np.flatnonzero(around)}}))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), float(a[3]) if len(a) > 3 else 5.0, int(a[4]) if len(a) > 4 else 12)
