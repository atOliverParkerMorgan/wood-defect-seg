"""Round 12 (2026-12-17): the seam inside the bark layer on the seam logs (cluster).

The release labels the thin seam of air between attached bark and the wood Crack on DUB_21/30 and Insect on
DUB_16/17/18/22/40 (the author's drawings, 2026-11-20). That rule sees the seam only where wood lies right under it.
Where the bark line lies below the seam (the inner bark on DUB_30, 2.25 mm; a deeper line elsewhere) the same seam is
inside the bark and stays Bark, so on neighbouring slices it switches between the seam class and Bark (DUB_30 z820-1140
at 240-275 deg; DUB_16 z834 at 200 deg, the author's screenshot).
Here: bark voxels, and background enclosed in the log, that are clear air (CT < AIR, the piece's median < MED) within DEPTH_MM of the bark's inner edge (the nearest non-bark tissue
inside the log), in voids at most THICK_MM across on the slice and 3-D pieces of at least MIN_MM3, take the log's
seam class (DUB_30's seam lies between the outer and the inner bark and was Background, Bark or Crack by slice).
python seam.py CASE OUT_DIR   (LABELS env: the current state)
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

SEAM = {"DUB_21": 5, "DUB_30": 5, "DUB_16": 6, "DUB_17": 6, "DUB_18": 6, "DUB_22": 6, "DUB_40": 6}
AIR, MED, DEPTH_MM, MIN_MM3, THICK_MM = -800, -850, 4.0, 5.0, 3.0  # clear air; inner bark tissue is ~-600..-750
case, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
if case not in SEAM:
    print("not a seam log", case); sys.exit(0)
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
nz = lab.shape[2]
cand = np.zeros(lab.shape, bool)
for z in range(nz):
    l2 = lab[:, :, z]
    if (l2 == 7).any() or not (l2 == 4).any():
        continue
    tissue = np.isin(l2, [1, 2, 3, 5, 6])  # inside the bark: wood and its defects
    d = ndi.distance_transform_edt(~tissue) * sp[0]
    inside = ndi.binary_fill_holes((l2 > 0) & (l2 < 7))
    c2 = ((l2 == 4) | ((l2 == 0) & inside)) & (ct[:, :, z] < AIR) & (d <= DEPTH_MM)
    if c2.any():  # a seam is thin: drop voids more than THICK_MM across (the gap under lifting bark stays background)
        lb, nl = ndi.label(c2)
        r = ndi.maximum(ndi.distance_transform_edt(c2), lb, range(1, nl + 1)) * sp[0]
        c2 &= np.isin(lb, np.nonzero(2 * r <= THICK_MM)[0] + 1)
    cand[:, :, z] = c2
cl, n = ndi.label(cand, structure=np.ones((3, 3, 3)))
vox = float(np.prod(sp))
sizes = ndi.sum(cand, cl, range(1, n + 1)) * vox
med = np.array([np.median(ct[cl == k]) if s_ >= MIN_MM3 else 0 for k, s_ in zip(range(1, n + 1), sizes)]) if n < 4000 else None
if med is None:  # many pieces: medians by sorting once
    idx = np.nonzero(cl)
    order = np.argsort(cl[idx], kind="stable"); labs_ = cl[idx][order]; vals = ct[idx][order]
    cuts = np.searchsorted(labs_, np.arange(1, n + 2))
    med = np.array([np.median(vals[cuts[i]:cuts[i + 1]]) if cuts[i + 1] > cuts[i] else 0 for i in range(n)])
keep = np.nonzero((sizes >= MIN_MM3) & (med < MED))[0] + 1
sel = np.isin(cl, keep)
x, y, z = np.nonzero(sel)
to = SEAM[case]
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16),
                    to=np.full(x.size, to, np.uint8), was=lab[x, y, z])
st = dict(case=case, to=to, pieces=int(keep.size), voxels=int(x.size), cm3=round(x.size * vox / 1000, 2),
          slices=int(np.unique(z).size))
(out / f"{case}.json").write_text(json.dumps(st)); print(st)
# crops: 8 slices spread over the log where most voxels change
if x.size:
    zz = np.bincount(z, minlength=nz)
    picks = [int(np.argmax(zz[a:b]) + a) for a, b in zip(np.linspace(0, nz, 9)[:-1].astype(int), np.linspace(0, nz, 9)[1:].astype(int)) if zz[a:b].any()]
    fig, axs = plt.subplots(2, len(picks), figsize=(4 * len(picks), 8), squeeze=False)
    for j, zc in enumerate(picks):
        m = z == zc
        pl = cl[x[m], y[m], zc]; big = np.bincount(pl).argmax(); mm = pl == big
        cx, cy = int(np.median(x[m][mm])), int(np.median(y[m][mm]))
        bx = slice(max(cx - 40, 0), cx + 40); by = slice(max(cy - 40, 0), cy + 40)
        after = lab[bx, by, zc].copy(); after[sel[bx, by, zc]] = to
        show(axs[0, j], ct[bx, by, zc], lab[bx, by, zc], f"{case} z{zc} before")
        show(axs[1, j], ct[bx, by, zc], after, f"after ({int(m.sum())} vox on the slice)")
    fig.tight_layout(); fig.savefig(out / f"{case}_crops.png", dpi=60); plt.close(fig)
