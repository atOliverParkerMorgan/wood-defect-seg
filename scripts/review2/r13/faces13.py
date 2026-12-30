"""Round 13: flat faces. A patch of a class that appears or ends between slices z and z+1 while the CT does not change is
a frame interval of a drawing or a slab of a rule, not the wood. Changes nothing.

Per class and slice pair: 8-connected patches of the difference whose inscribed radius is >= RAD mm and area >= AREA mm2,
where the CT either side agrees (mean |dCT| over the patch, CT smoothed 3x3, < DCT) and the face is not at label 7 or a
scan end. Writes OUT/CASE_faces.json. python faces13.py CASE OUT  (LABELS env)"""
import json, os, sys, time
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
T0 = time.time()
RAD, AREA, DCT = {2: 2.6, 3: 2.0, 4: 1.9, 5: 1.6, 6: 1.6}, {2: 50, 3: 25, 4: 40, 5: 15, 6: 12}, 90
NAMES = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"]
case, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
sx = float(meta["zooms"][0]); S8 = np.ones((3, 3), bool)
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
valid = [z for z in range(lab.shape[2]) if (lab[::4, ::4, z] != 7).all() and lab[::4, ::4, z].any()]
z0, z1 = valid[0], valid[-1]
F = []
for z in range(z0, z1):
    a, b = lab[:, :, z], lab[:, :, z + 1]
    d = a != b
    if not d.any():
        continue
    sm = None
    for k in range(2, 7):
        m = d & ((a == k) | (b == k)) & (a > 0) & (b > 0)          # material on both sides: not the outline
        if np.count_nonzero(m) * sx * sx < AREA[k]:
            continue
        e = ndi.binary_erosion(m, S8, iterations=max(1, int(RAD[k] / sx) - 1))
        if not e.any():
            continue
        cl, n = ndi.label(m, S8)
        for i in np.unique(cl[e]):
            q = cl == i; area = np.count_nonzero(q) * sx * sx
            if area < AREA[k]:
                continue
            s = ndi.find_objects(q)[0]
            rad = float(ndi.distance_transform_edt(np.pad(q[s], 1)).max()) * sx
            if rad < RAD[k]:
                continue
            if sm is None:
                sm = np.abs(ndi.uniform_filter(ct[:, :, z].astype(np.float32), 3) - ndi.uniform_filter(ct[:, :, z + 1].astype(np.float32), 3))
            dct = float(sm[q].mean())
            if dct > DCT:
                continue
            x, y = (int(np.median(v)) for v in np.nonzero(q))
            gain = np.count_nonzero(q & (b == k)) > np.count_nonzero(q & (a == k))
            other = (a if gain else b)[q]
            F.append(dict(cls=NAMES[k], z=z, starts=bool(gain), other=NAMES[int(np.bincount(other).argmax())], area=round(area, 1), rad=round(rad, 1),
                          dct=round(dct), x=x, y=y, box=[s[0].start, s[0].stop - 1, s[1].start, s[1].stop - 1], end=min(z - z0, z1 - z)))
F.sort(key=lambda f: -f["area"] * f["rad"])
(out / f"{case}_faces.json").write_text("[\n" + ",\n".join(map(json.dumps, F)) + "\n]")
print(case, len(F), "faces", {n: sum(f["cls"] == n for f in F) for n in NAMES[2:7]}, round(time.time() - T0), "s")
