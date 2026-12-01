"""Where things are on a slice, for placing exact edits (configs/edits.json): the 8-connected pieces of the given
classes on slice z (centroid x, y, voxels, bounding box, the classes around them), the log's centre, and the pins whose
slice reach covers z. Labels from the case's final labels (or LABELS=path).

    python locate.py CASE Z [CLASS ...]          (cwd: the data repo; on a compute node, `srun -p fast`)
    python locate.py CASE comp X Y Z             the 3-D piece (26-connected) of the class at voxel (x, y, z): its
                                                 volume, box and area per slice along the log, every 4th slice
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes
from wood_seg.annotation.bark.pipeline import slice_of

NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect", "Ignore"]


def main(case, z, classes):
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax = int(meta["axis"])
    lp = os.environ.get("LABELS") or str(d / "final" / f"{case}.nii.gz")
    L = np.asarray(slice_of(volumes.load(lp, np.uint8).data, ax, z))
    mat = (L > 0) & (L != 7)
    c = np.argwhere(mat).mean(axis=0) if mat.any() else (0, 0)
    print(json.dumps({"case": case, "z": z, "labels": lp, "centre_xy": [round(float(v)) for v in c],
                      "counts": {NAMES[k]: int(n) for k, n in enumerate(np.bincount(L.ravel(), minlength=8)) if n}}))
    for k in classes:
        lab, n = ndi.label(L == k, np.ones((3, 3), bool))
        objs = ndi.find_objects(lab)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        for i in np.argsort(sizes[1:])[::-1][:25] + 1:
            o = objs[i - 1]
            pts = np.argwhere(lab[o] == i) + [o[0].start, o[1].start]
            ring = ndi.binary_dilation(lab == i, np.ones((3, 3), bool)) & (lab != i)
            near = np.bincount(L[ring], minlength=8)
            print(json.dumps({"class": NAMES[k], "vox": int(sizes[i]), "xy": [int(v) for v in pts.mean(0).round()],
                              "box": [[o[0].start, o[0].stop - 1], [o[1].start, o[1].stop - 1]],
                              "around": {NAMES[j]: int(near[j]) for j in np.flatnonzero(near)}}))
    pins_doc = d / "pins.json"
    if pins_doc.exists():
        half = json.loads(pins_doc.read_text()).get("half_slices", 20)
        for r in json.loads(pins_doc.read_text())["pins"]:
            pz = r.get("z")
            if pz is not None and abs(int(pz) - z) <= half:
                print("PIN", json.dumps({k: r.get(k) for k in ("id", "target", "label", "rule", "voxels", "ok", "x",
                                                                "y", "z") if k in r}))


def comp(case, x, y, z):
    d = Path("data/annotation/cases") / case
    lp = os.environ.get("LABELS") or str(d / "final" / f"{case}.nii.gz")
    v = volumes.load(lp, np.uint8)
    L = v.data
    k = int(L[x, y, z])
    r = 40
    sub = tuple(slice(max(q - r * f, 0), q + r * f + 1) for q, f in ((x, 1), (y, 1), (z, 6)))
    S = L[sub] == k
    lab, _ = ndi.label(S, np.ones((3, 3, 3), bool))
    m = lab == lab[x - sub[0].start, y - sub[1].start, z - sub[2].start]
    w = np.argwhere(m) + [s_.start for s_ in sub]
    print(json.dumps({"class": NAMES[k], "vox": int(m.sum()), "mm3": round(float(m.sum() * np.prod(v.zooms)), 1),
                      "box": [[int(w[:, i].min()), int(w[:, i].max())] for i in range(3)],
                      "touches_crop_edge": bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()
                                                or m[..., 0].any() or m[..., -1].any())}))
    per = m.sum(axis=(0, 1))
    zs = np.flatnonzero(per)
    print("area per slice:", [(int(q + sub[2].start), int(per[q])) for q in zs[::4]])


if __name__ == "__main__":
    if sys.argv[2] == "comp":
        comp(sys.argv[1], *(int(a) for a in sys.argv[3:6]))
    else:
        main(sys.argv[1], int(sys.argv[2]), [int(a) for a in sys.argv[3:]] or [2, 3, 5, 6])
