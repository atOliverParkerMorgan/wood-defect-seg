"""Round 12 (2026-12-17): crack pieces that are gallery tunnels (cluster).

The image review found small tunnels labelled Crack beside identical tunnels labelled Insect (DUB_14/17/40/18: "small
isolated dark voids are split between crack and insect with no visible rule"). A crack (a check, a shake) runs along
the log for many slices; a beetle's tunnel crossing the cross-section is seen on a few slices only. A 26-connected
piece of Crack is taken for a tunnel when
  - it spans at most ZMAX slices along the log (ZMAX_MM),
  - it is at most VMAX_CM3,
  - no longer crack piece lies within NEAR voxels of it (a crack broken into pieces by a thin gap stays crack),
  - it does not touch the label-7 ends or lie within END slices of them (end checks),
  - it is not a straight line across the section (PCA ratio > LINE_RATIO and longer than LINE_MM: a thin check),
  - on DUB_21/30 it does not touch Bark (the seam there is Crack, the author's drawing).
A piece with Rot on at least 15 % of the shell 3 voxels around it becomes Rot (a fissure in decayed wood, DUB_36). Of
the others, a piece mostly surrounded by Knot stays Crack (a check in a knot), and a piece with Bark within BARK_NEAR
voxels in plane becomes Insect (a gallery at the cambium); one deep in the wood stays Crack.
Pieces touching Insect are counted apart (`touch_insect`). Writes OUT/CASE.npz (x, y, z, to=6, was=5), OUT/CASE.json and
crops of the largest pieces (OUT/CASE_crops.png). python crack_short.py CASE OUT_DIR   (LABELS env overrides)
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

ZMAX_MM, VMAX_CM3, NEAR, END, LINE_RATIO, LINE_MM = 6.0, 0.15, 4, 30, 5.0, 10.0
SEAM_CRACK = {"DUB_21", "DUB_30"}
BARK_NEAR = 20  # voxels in plane (~15 mm): galleries of the bark beetles lie at the cambium
case, out = sys.argv[1], Path(sys.argv[2])
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
lab = np.asarray(nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
nz = lab.shape[2]
valid = [z for z in range(nz) if (lab[:, :, z] == 7).mean() < 0.2 and ((lab[:, :, z] > 0) & (lab[:, :, z] < 7)).sum() > 5000]
z0, z1 = valid[0] + END, valid[-1] - END
cr = lab == 5
cl, n = ndi.label(cr, structure=np.ones((3, 3, 3)))
objs = ndi.find_objects(cl)
vox = float(np.prod(sp)) / 1000
zmax = int(round(ZMAX_MM / sp[2]))
long_ = np.zeros(n + 1, bool)
short = []
for k, sl in enumerate(objs, 1):
    zl = sl[2].stop - sl[2].start
    if zl > zmax:
        long_[k] = True
    else:
        short.append(k)
longmask = long_[cl]
take, recs, tos = [], [], []
for k in short:
    sl = objs[k - 1]
    if sl[2].start < z0 or sl[2].stop > z1:
        continue
    m = cl[sl] == k
    v = int(m.sum())
    if v * vox > VMAX_CM3:
        continue
    pad = tuple(slice(max(s.start - NEAR, 0), min(s.stop + NEAR, d)) for s, d in zip(sl, lab.shape))
    mm = np.zeros(tuple(p.stop - p.start for p in pad), bool)
    off = tuple(s.start - p.start for s, p in zip(sl, pad))
    mm[tuple(slice(o, o + d) for o, d in zip(off, m.shape))] = m
    dil = ndi.binary_dilation(mm, iterations=NEAR)
    if (dil & longmask[pad]).any():
        continue
    d1 = ndi.binary_dilation(mm, iterations=2)
    if case in SEAM_CRACK and (d1 & (lab[pad] == 4)).any():
        continue
    px, py = np.nonzero(m.any(2))
    if px.size > 3:
        ev = np.linalg.eigvalsh(np.cov(np.vstack([px, py]).astype(float)) + 1e-6 * np.eye(2))
        ratio, length = float(np.sqrt(ev[1] / ev[0])), float(4 * np.sqrt(ev[1]) * sp[0])
        if ratio > LINE_RATIO and length > LINE_MM:
            continue
    ins = bool((ndi.binary_dilation(mm, iterations=1) & (lab[pad] == 6)).any())
    shell = ndi.binary_dilation(mm, iterations=3) & ~mm
    nb = np.bincount(lab[pad][shell], minlength=8)
    if nb[3] >= 0.15 * shell.sum():
        to = 3  # a fissure in decayed wood
    elif nb[2] > max(nb[3], nb[6], nb[4]) and nb[2] > 0.3 * shell.sum():
        continue  # a check inside a knot stays crack
    else:
        bx = tuple(slice(max(s_.start - BARK_NEAR, 0), min(s_.stop + BARK_NEAR, d_)) for s_, d_ in zip(sl[:2], lab.shape[:2]))
        if not (lab[bx[0], bx[1], sl[2]] == 4).any():
            continue  # deep in the wood, away from the cambium: no gallery evidence, stays crack
        to = 6
    take.append(k); tos.append(to)
    recs.append(dict(id=k, to=to, z=[sl[2].start, sl[2].stop - 1], x=[sl[0].start, sl[0].stop - 1], y=[sl[1].start, sl[1].stop - 1],
                     voxels=v, touch_insect=ins))
lut = np.zeros(n + 1, np.uint8); lut[take] = tos
tov = lut[cl]
x, y, z = np.nonzero(tov)
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16),
                    to=tov[x, y, z], was=np.full(x.size, 5, np.uint8))
st = dict(case=case, crack_pieces=n, short_taken=len(take), voxels=int(x.size), cm3=round(x.size * vox, 3),
          crack_cm3=round(float(cr.sum()) * vox, 2), touching_insect=sum(r["touch_insect"] for r in recs), to_rot=sum(r["to"] == 3 for r in recs))
(out / f"{case}.json").write_text(json.dumps(dict(st, pieces=recs)))
print(st)
big = sorted(recs, key=lambda r: -r["voxels"])[:16]
if big:
    nc = min(len(big), 8); nr = 2 * ((len(big) + 7) // 8)
    fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 4 * nr), squeeze=False)
    for a in axs.ravel(): a.axis("off")
    for j, r in enumerate(big):
        zc = (r["z"][0] + r["z"][1]) // 2
        cx, cy = (r["x"][0] + r["x"][1]) // 2, (r["y"][0] + r["y"][1]) // 2
        bx = slice(max(cx - 40, 0), cx + 40); by = slice(max(cy - 40, 0), cy + 40)
        rr, cc = 2 * (j // 8), j % 8
        show(axs[rr, cc], ct[bx, by, zc], None, f"{case} z{zc} {r['voxels']} vox z{r['z']} -> {'Rot' if r['to'] == 3 else 'Insect'}")
        show(axs[rr + 1, cc], ct[bx, by, zc], lab[bx, by, zc], "labels (the piece is red now)")
    fig.tight_layout(); fig.savefig(out / f"{case}_crops.png", dpi=60); plt.close(fig)
