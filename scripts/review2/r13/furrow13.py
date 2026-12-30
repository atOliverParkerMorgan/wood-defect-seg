"""Defect labels on open air: Crack / Rot / Insect voxels darker than -700 HU that belong to the air outside the log.
python furrow13.py OUT CASE...   (LABELS dir env, CT from meta.json) -> OUT/CASE.json: per class cm3 and the largest pieces.
Outside air = air reached from the slice border when passages narrower than ~3 mm are closed (a radial crack that opens
at the bark keeps its own air; a furrow or a missing piece of bark does not)."""
import json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for case in sys.argv[2:]:
    lab = np.asarray(nib.load(f"{os.environ['LABELS']}/{case}.nii.gz").dataobj).astype(np.uint8)
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sp = [float(v) for v in meta["zooms"]]
    ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16); hit = np.zeros(lab.shape, bool)
    r = 1.5 / sp[0]; k = int(np.ceil(r)); g = np.mgrid[-k:k + 1, -k:k + 1]; ball = (g ** 2).sum(0) <= r * r
    for z in range(lab.shape[2]):
        s = lab[:, :, z]
        if not np.isin(s, [3, 5, 6]).any():
            continue
        air = ct[:, :, z] < -700; op = ndi.binary_erosion(air, ball, border_value=1); c, n = ndi.label(op)
        edge = np.unique(np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])); core = np.isin(c, edge[edge > 0])
        hit[:, :, z] = ndi.binary_dilation(core, ball) & air & np.isin(s, [3, 5, 6])
    c, n = ndi.label(hit, np.ones((3, 3, 3))); sz = np.bincount(c.ravel()); vx = float(np.prod(sp)) / 1000; ob = ndi.find_objects(c); top = []
    for i in np.argsort(-sz[1:])[:12] + 1 if n else []:
        o = ob[i - 1]; q = c[o] == i; zc = int(np.median(np.nonzero(q)[2])); xx, yy = np.nonzero(q[:, :, zc]); xx, yy = (xx, yy) if len(xx) else np.nonzero(q.any(2))
        top.append(dict(cm3=round(sz[i] * vx, 3), z=[o[2].start, o[2].stop - 1], at=[int(o[0].start + np.median(xx)), int(o[1].start + np.median(yy)), o[2].start + zc],
                        cls=np.bincount(lab[o][q], minlength=8)[[3, 5, 6]].tolist()))
    rep = dict(case=case, cm3={str(k): round(float(np.count_nonzero(hit & (lab == k))) * vx, 2) for k in (3, 5, 6)}, top=top)
    (out / f"{case}.json").write_text(json.dumps(rep)); print(case, rep["cm3"], [(t["cm3"], t["at"]) for t in top[:3]], flush=True)
