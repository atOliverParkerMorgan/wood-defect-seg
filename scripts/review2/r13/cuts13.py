"""Verdict pieces whose ends cut a void: python cuts13.py VERDICT_DIR CASE  (LABELS env = labels before the verdicts)
For every connected changed piece: how many of its air voxels meet, one slice further along the log, air of the class it had before."""
import json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
d, case = Path(sys.argv[1]), sys.argv[2]
e = np.load(d / f"{case}.npz"); q = np.stack([e[k].astype(int) for k in "xyz"], 1)
lab = np.asarray(nib.load(f"{os.environ['LABELS']}/{case}.nii.gz").dataobj).astype(np.uint8); new = lab.copy(); new[tuple(q.T)] = e["to"]
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); ct = np.asarray(nib.load(meta["ct"]).dataobj)
for to in (0, 3, 5, 6):
    for was in (0, 3, 5, 6):
        s = (e["to"] == to) & (e["was"] == was)
        if to == was or s.sum() < 30: continue
        m = np.zeros(lab.shape, bool); m[tuple(q[s].T)] = True; c, n = ndi.label(m, np.ones((3, 3, 3))); sz = np.bincount(c.ravel())
        for i, o in enumerate(ndi.find_objects(c), 1):
            if sz[i] < 100: continue
            g = tuple(slice(max(a.start - 1, 0), a.stop + 1) for a in o); p = c[g] == i; air = np.asarray(ct[g]) < -500; L = new[g]; cut = []
            for sh in (1, -1):
                nb = np.roll(p, sh, 2) & ~p & air & np.roll(air, sh, 2) & (L == was); cut.append(int(nb.sum()))
            if max(cut) >= 12:
                z = np.nonzero(p)[2]; xy = np.nonzero(p)
                print(f"{case} {was}>{to} vox {sz[i]} cut {cut} z {o[2].start}-{o[2].stop - 1} at {int(np.median(z)) + g[2].start}:{int(np.median(xy[0])) + g[0].start}:{int(np.median(xy[1])) + g[1].start}", flush=True)
