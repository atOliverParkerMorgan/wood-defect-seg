"""Round 12: the faint bark/wood seam as a valley in the CT, on the Insect seam logs (cluster or laptop).

seam.py takes the seam where it is clear air (CT < -800). A seam a voxel thin reads -550..-800 (partial volume) and on
the dark-band logs the wood under it reads about -420, so on DUB_17 z925-1075 the same seam line was labelled on some
slices only (review A7). Here, per slice in the unrolled rim (polar.unwrap: rows 0.5 voxel deep, 1440 angles):
  - per angle, the bark edge e = the deepest Bark row in the top 25 mm (angles without bark are skipped);
  - the darkest row r* in [e - 2 voxels, e + 8 voxels] of the lightly smoothed CT;
  - a seam column when CT(r*) < ABS and CT(r*) is at least PROM darker than both the mean 2-4 voxels above and 2-4
    voxels below (a valley, not the dark band, which is dark on one side only);
  - seam columns in runs of at least RUN_DEG along the angle with r* changing by at most 1.5 voxels between columns;
  - the valley's rows (CT under the midpoint between CT(r*) and its sides, at most 1.5 voxels from r*) are mapped
    back to voxels labelled Background, Wood or Bark;
  - 3-D pieces (with the seam already labelled) of at least MIN_MM3 spanning at least 3 slices.
python seam3.py CASE OUT [z0 z1]   (LABELS env; CT_NPY for a .npy CT, else the case meta)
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
from polar import unwrap, NA  # noqa: E402

SEAM = {"DUB_16": 6, "DUB_17": 6, "DUB_18": 6, "DUB_22": 6, "DUB_40": 6}
ABS, PROM, RUN_DEG, MIN_MM3 = -550, 150, 3.0, 5.0
case, out = sys.argv[1], Path(sys.argv[2])
cls = SEAM[case]
out.mkdir(parents=True, exist_ok=True)
root = Path("data/annotation/cases") / case
labimg = nib.load(os.environ["LABELS"])
sp = [float(v) for v in labimg.header.get_zooms()[:3]]
vox = float(np.prod(sp))
if "CT_NPY" in os.environ:
    ct = np.load(os.environ["CT_NPY"], mmap_mode="r")
else:
    ct = np.asarray(nib.load(json.loads((root / "meta.json").read_text())["ct"]).dataobj).astype(np.int16)
nz_all = labimg.shape[2]
z0, z1 = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, nz_all - 1)
lab0 = np.asarray(labimg.dataobj[:, :, z0:z1 + 1]).astype(np.uint8)
nx, ny, nz = lab0.shape
cand = np.zeros(lab0.shape, bool)
th = np.linspace(0, 2 * np.pi, NA, endpoint=False)
TOP = int(25 / sp[0] / 0.5)
UP, DN = 4, 16                     # rows (0.5 voxel): 2 voxels above the bark edge, 8 below
RUN = int(RUN_DEG / 360 * NA)
stats = dict(cols=0, seam_cols=0)
for k in range(nz):
    L = lab0[:, :, k]
    if (L == 7).any() or not (L == 4).any():
        continue
    C2 = np.asarray(ct[:, :, z0 + k])
    c, l, (cx, cy, rout, _) = unwrap(C2, L, sp[0])
    c = ndi.gaussian_filter(c, (0.7, 1.5), mode=("nearest", "wrap"))
    nr = c.shape[0]
    bk = (l[:TOP] == 4)
    has = bk.any(0)
    e = np.where(has, TOP - 1 - np.argmax(bk[::-1], 0), -1)
    rs = np.full(NA, -1); ok = np.zeros(NA, bool); vmin = np.zeros(NA); side = np.zeros(NA)
    for j in np.nonzero(has)[0]:
        a, b = max(e[j] - UP, 8), min(e[j] + DN, nr - 9)
        if b <= a:
            continue
        r = a + int(np.argmin(c[a:b + 1, j]))
        v = c[r, j]
        above = c[r - 8:r - 3, j].mean(); below = c[r + 4:r + 9, j].mean()
        stats["cols"] += 1
        if v < ABS and v < above - PROM and v < below - PROM:
            ok[j] = True; rs[j] = r; vmin[j] = v; side[j] = min(above, below)
    # runs along the angle with a continuous valley depth
    keep = np.zeros(NA, bool)
    j = 0
    while j < NA:
        if not ok[j]:
            j += 1; continue
        s = j
        while j + 1 < NA and ok[j + 1] and abs(rs[j + 1] - rs[j]) <= 3:
            j += 1
        if j - s + 1 >= RUN:
            keep[s:j + 1] = True
        j += 1
    stats["seam_cols"] += int(keep.sum())
    for j in np.nonzero(keep)[0]:
        half = (vmin[j] + side[j]) / 2
        for r in range(rs[j] - 3, rs[j] + 4):
            if 0 <= r < nr and c[r, j] < half:
                rr = rout[j] - r * 0.5
                x = int(round(cx + np.cos(th[j]) * rr)); y = int(round(cy + np.sin(th[j]) * rr))
                if 0 <= x < nx and 0 <= y < ny and L[x, y] in (0, 1, 4):
                    cand[x, y, k] = True
have = lab0 == cls
cl, n = ndi.label(cand | have, structure=np.ones((3, 3, 3)))
lab = lab0.copy()
if n:
    objs = ndi.find_objects(cl)
    sz = ndi.sum(cand | have, cl, range(1, n + 1)) * vox
    good = [i + 1 for i in range(n) if sz[i] >= MIN_MM3 and objs[i][2].stop - objs[i][2].start >= 3]
    lab[cand & np.isin(cl, good)] = cls
ch = lab != lab0
x, y, zz = np.nonzero(ch)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=(zz + z0).astype(np.uint16),
                    to=lab[ch], was=lab0[ch])
was = {int(a): int((lab0[ch] == a).sum()) for a in np.unique(lab0[ch])} if ch.any() else {}
summ = dict(case=case, cls=cls, changed=int(ch.sum()), mm3=round(float(ch.sum()) * vox, 1), was=was, z=[z0, z1], **stats)
(out / f"{case}.json").write_text(json.dumps(summ))
print(json.dumps(summ))
