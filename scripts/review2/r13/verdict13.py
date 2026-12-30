"""Apply the verdict edits to the current state and clear the crumbs they leave. python verdict13.py CASE EDITS OUT (LABELS env)
A crumb: a piece of the class that was replaced, touching the change, under 5 % of it and nowhere wider than 2.4 mm across."""
import os, sys
from collections import Counter
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
case, ed, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
im = nib.load(os.environ["LABELS"]); lab = np.asarray(im.dataobj).astype(np.uint8); new = lab.copy(); sx = float(im.header.get_zooms()[0]); S = np.ones((3, 3, 3), bool); n = stale = 0
f = ed / f"{case}.npz"
if f.exists():
    e = np.load(f); q = np.stack([e[k].astype(int) for k in "xyz"], 1); ok = new[tuple(q.T)] == e["was"]; stale = int((~ok).sum()); q, to, was = q[ok], e["to"][ok], e["was"][ok]
    new[tuple(q.T)] = to
    for t, w in sorted(set(zip(to.tolist(), was.tolist()))):
        if 0 in (t, w) or 7 in (t, w): continue
        p = q[(to == t) & (was == w)]; o = np.maximum(p.min(0) - 6, 0); g = tuple(slice(a, b + 7) for a, b in zip(o, p.max(0)))
        m = np.zeros(new[g].shape, bool); m[tuple((p - o).T)] = True
        pc, k = ndi.label(m, S); size = np.bincount(pc.ravel()); near = ndi.grey_dilation(pc, size=(3, 3, 3)); cl, _ = ndi.label(new[g] == w, S)
        for i, s in enumerate(ndi.find_objects(cl), 1):
            c = cl[s] == i; v = near[s][c]
            if not v.any(): continue
            sz = int(c.sum()); own = int(np.bincount(v[v > 0]).argmax())
            if sz > .05 * size[own]: continue
            r = max(ndi.distance_transform_edt(np.pad(c[:, :, j], 1)).max() for j in range(c.shape[2]))
            if r * sx <= 1.2: new[g][s][c] = t; n += sz
x, y, z = np.nonzero(new != lab)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=new[x, y, z], was=lab[x, y, z])
nib.save(nib.Nifti1Image(new, im.affine, im.header), str(out / f"{case}.nii.gz")); print(case, "verdict voxels", len(x), "crumbs", n, "stale", stale)
