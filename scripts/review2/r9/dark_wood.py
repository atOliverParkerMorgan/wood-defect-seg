"""Decayed tissue left as Healthy wood: candidates for missed rot (round 9, DUB_35's knot pocket at z 700-890 was
wood with crack specks while the same pocket was Rot further along the log).

Per log: Healthy wood voxels whose CT lies DROP below the log's wood grey (meta.json "wood" median) and above the air
(AIR), deeper than SURF_MM under the log's surface on their slice (the dried band under the bark of stored logs is
dark too, and wood), in 3-D pieces (26-connected) of at least MIN_MM3; per piece its volume, extent, median CT, the
labels around it, and a point.

    python dark_wood.py LABELS_DIR OUT_DIR CASE [CASE ...]      (cwd: the data repo; compute node)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes
from wood_seg.annotation.bark.pipeline import slice_of

DROP = 300.0
AIR = -850.0
SURF_MM = 25.0
MIN_MM3 = 300.0
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect", "Ignore"]


def main():
    labels_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for case in sys.argv[3:]:
        d = Path("data/annotation/cases") / case
        meta = json.loads((d / "meta.json").read_text())
        ax = int(meta["axis"])
        lab = volumes.load(labels_dir / f"{case}.nii.gz", np.uint8)
        L = lab.data
        ct = volumes.load(meta["ct"]).data
        wood = float(meta["wood"][0])
        sp = [float(z) for k, z in enumerate(lab.zooms) if k != ax]
        cand = np.zeros(L.shape, bool)
        for z in range(L.shape[ax]):
            Ls = np.asarray(slice_of(L, ax, z))
            w = Ls == 1
            if not w.any():
                continue
            solid = ndi.binary_fill_holes((Ls > 0) & (Ls != 7))
            dep = ndi.distance_transform_edt(solid, sampling=sp)
            C = np.asarray(slice_of(ct, ax, z), np.float32)
            slice_of(cand, ax, z)[...] = w & (C < wood - DROP) & (C > AIR) & (dep > SURF_MM)
        vox = float(np.prod(lab.zooms))
        cl, n = ndi.label(cand, np.ones((3, 3, 3), bool))
        sizes = np.bincount(cl.ravel(), minlength=n + 1) * vox
        sizes[0] = 0
        keep = np.flatnonzero(sizes >= MIN_MM3)
        objs = ndi.find_objects(cl)
        items = []
        for i in keep[np.argsort(sizes[keep])[::-1]][:40]:
            o = objs[i - 1]
            m = cl[o] == i
            pts = np.argwhere(m)
            c = pts.mean(0)
            p = pts[np.argmin(((pts - c) ** 2).sum(1))] + [s.start for s in o]
            ring = ndi.binary_dilation(m, np.ones((3, 3, 3), bool)) & ~m
            around = np.bincount(L[o][ring], minlength=8)
            items.append({"point": [int(v) for v in p], "mm3": round(float(sizes[i]), 1),
                          "box": [[s.start, s.stop - 1] for s in o],
                          "ct_median": round(float(np.median(np.asarray(ct[o], np.float32)[m]))),
                          "around": {NAMES[j]: int(around[j]) for j in np.flatnonzero(around)}})
        doc = {"case": case, "wood_grey": wood, "pieces": int(len(keep)),
               "cm3": round(float(sizes[keep].sum()) / 1e3, 2), "items": items}
        (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
        print(case, "pieces", doc["pieces"], "cm3", doc["cm3"], flush=True)


if __name__ == "__main__":
    main()
