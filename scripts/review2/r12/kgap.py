"""Round 12: holes in knots and rot along z and in plane (cluster).

  z gap     in one (x, y) column, a run of at most ZGAP slices labelled Wood between two runs of Knot (or Rot), whose
            CT lies within CT_TOL of the mean of the two voxels that bound it: the object continues through it
            (the label skipped a few frames). Filled with the class.
  hole      in one slice, a Wood hole of at most HOLE_PX pixels fully enclosed by Knot (or Rot): filled.
Knot first, then rot (rot does not fill holes the knot pass just filled). Writes OUT/CASE.npz (x, y, z, to, was),
OUT/CASE.json (counts per class and kind, the largest 3-D pieces of change with their boxes), OUT/CASE_crops.png
(longitudinal planes through the largest pieces: CT | before | after).   python kgap.py CASE OUT   (LABELS env)
"""
import json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from view import show  # noqa: E402

ZGAP, CT_TOL, HOLE_PX = 8, 150, 40
case, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
vox = float(np.prod(sp))
lab0 = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
lab = lab0.copy()
nx, ny, nz = lab.shape
stats = {}

for c in (2, 3):
    # z gaps, column by column, only where the class exists in the column
    cols = np.nonzero((lab == c).any(2))
    nzg = 0
    for i, j in zip(*cols):
        col = lab[i, j, :]
        zc = np.nonzero(col == c)[0]
        if zc.size < 2:
            continue
        d = np.diff(zc)
        for k in np.nonzero((d > 1) & (d <= ZGAP + 1))[0]:
            a, b = zc[k], zc[k + 1]
            gap = slice(a + 1, b)
            if not (col[gap] == 1).all():
                continue
            ref = (int(ct[i, j, a]) + int(ct[i, j, b])) / 2
            if np.abs(ct[i, j, gap].astype(np.int32) - ref).max() > CT_TOL:
                continue
            lab[i, j, gap] = c
            nzg += b - a - 1
    # in-plane holes
    nh = 0
    for z in np.nonzero((lab == c).any((0, 1)))[0]:
        m = lab[:, :, z] == c
        holes = ndi.binary_fill_holes(m) & ~m
        if not holes.any():
            continue
        hl, n = ndi.label(holes)
        sz = ndi.sum(holes, hl, range(1, n + 1))
        for k in np.nonzero(sz <= HOLE_PX)[0]:
            hm = hl == k + 1
            if (lab[:, :, z][hm] == 1).all():
                lab[:, :, z][hm] = c
                nh += int(sz[k])
    stats[{2: "knot", 3: "rot"}[c]] = dict(zgap=int(nzg), hole=int(nh))

ch = lab != lab0
x, y, z = np.nonzero(ch)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16),
                    to=lab[ch], was=lab0[ch])
cl, n = ndi.label(ch, structure=np.ones((3, 3, 3)))
top = []
if n:
    sz = ndi.sum(ch, cl, range(1, n + 1))
    objs = ndi.find_objects(cl)
    for k in np.argsort(-sz)[:8]:
        s = objs[k]
        top.append(dict(mm3=round(float(sz[k]) * vox, 1), to=int(lab[s][cl[s] == k + 1][0]), x=[s[0].start, s[0].stop - 1],
                        y=[s[1].start, s[1].stop - 1], z=[s[2].start, s[2].stop - 1]))
summ = dict(case=case, changed=int(ch.sum()), mm3=round(float(ch.sum()) * vox, 1), stats=stats, pieces=n, top=top)
(out / f"{case}.json").write_text(json.dumps(summ, indent=0))
show_n = top[:6]
if show_n:
    fig, axs = plt.subplots(3, len(show_n), figsize=(3 * len(show_n), 9), squeeze=False)
    for i, r in enumerate(show_n):
        xc = (r["x"][0] + r["x"][1]) // 2
        yc = (r["y"][0] + r["y"][1]) // 2
        by = slice(max(0, yc - 40), yc + 40); bz = slice(max(0, r["z"][0] - 40), r["z"][1] + 40)
        c2 = ct[xc, by, bz]
        show(axs[0, i], c2, None, f"x{xc} z{bz.start}-{bz.stop} {r['mm3']}mm3")
        show(axs[1, i], c2, lab0[xc, by, bz], "before")
        show(axs[2, i], c2, lab[xc, by, bz], "after")
    fig.tight_layout(); fig.savefig(out / f"{case}_crops.png", dpi=70); plt.close(fig)
print(json.dumps({k: v for k, v in summ.items() if k != "top"}))
