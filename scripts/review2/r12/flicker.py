"""Round 12 (2026-12-17): labels that flicker for one or two slices along the log (cluster).

The author: "make sure there are no inconsistencies in frame intervals ... consistent across neighbouring CT slices".
A voxel whose class on slice z differs from slices z-1 and z+1 while those two agree (1-slice run), or whose class on
z and z+1 differs from z-1 and z+2 while those agree (2-slice run, RUN2 classes only), takes the neighbours' class.
Physically no class lives for 0.4-0.8 mm along the log only: knots, rot, bark and checks run along the grain; a
beetle gallery across the section is at least 1.5 mm (4 slices) thick. Label 7 and its neighbours are left alone.
The outline against air (background vs wood or bark) follows the CT on each slice and is not smoothed, and a Crack or
Insect voxel that is clear air (CT < AIRB) is never removed (a thin seam the CT shows on one slice stays). Air (CT < AIRB; < AIRW where labelled wood)
in a gap of at most GAP slices along the log between Crack (or Insect) on both sides takes that class: a gallery or a
seam seen on slices z-3 and z+3 runs through z where the CT shows the same void (DUB_16 z834, the author's example). Gaps up
to GAP_LONG slices (1.6 cm) are bridged only where the whole gap is air (DUB_14 z478-518 at 266 deg).
Writes OUT/CASE.npz (x, y, z, to, was), OUT/CASE.json (counts per was->to), OUT/CASE_crops.png (largest clusters).
python flicker.py CASE OUT_DIR   (LABELS env: the current state, ~/rv15/after/CASE.nii.gz)
"""
import json, os, sys
from collections import Counter
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from view import show  # noqa: E402

RUN2 = {1, 4}  # 2-slice runs only between wood and bark (the smoothed bark line)
SURF = ({0, 1}, {0, 4})  # the outline against air follows the CT on each slice: never smoothed
SEAM_CRACK = {"DUB_21", "DUB_30"}
BRIDGE, GAP, GAP_LONG, AIRB, AIRW = (5, 6), 6, 40, -800, -850  # air (wood-labelled voxels: clearer air; the dark band of DUB_16 is ~-700)  # air in a gap of <= GAP slices between Crack (Insect) on both sides takes it
case, out = sys.argv[1], Path(sys.argv[2])
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
nz = lab.shape[2]
new = lab.copy()
cnt = Counter()
for z in range(1, nz - 1):
    a, b, c = lab[:, :, z - 1], lab[:, :, z], lab[:, :, z + 1]
    f = (a == c) & (b != a) & (a != 7) & (b != 7)
    for p_ in SURF:
        f &= ~(np.isin(a, list(p_)) & np.isin(b, list(p_)))
    f &= ~(np.isin(b, [5, 6]) & (ct[:, :, z] < AIRB))  # a void the CT shows keeps its Crack / Insect
    if f.any():
        new[:, :, z][f] = a[f]
        for (w, t), k in Counter(zip(b[f].tolist(), a[f].tolist())).items():
            cnt[f"1:{w}->{t}"] += k
for z in range(1, nz - 2):
    a, b, c, d = new[:, :, z - 1], new[:, :, z], new[:, :, z + 1], new[:, :, z + 2]
    f = (a == d) & (b != a) & (c != a) & np.isin(a, list(RUN2)) & np.isin(b, list(RUN2)) & np.isin(c, list(RUN2))
    if f.any():
        for (w, t), k in Counter(zip(b[f].tolist(), a[f].tolist())).items():
            cnt[f"2:{w}->{t}"] += k
        for (w, t), k in Counter(zip(c[f].tolist(), a[f].tolist())).items():
            cnt[f"2:{w}->{t}"] += k
        new[:, :, z][f] = a[f]; new[:, :, z + 1][f] = a[f]
# bridge: per column (x, y), the gap between two runs of a class along z. Gaps of <= GAP slices: the air in them takes
# the class. Gaps of <= GAP_LONG slices: only where the whole gap is air (a continuous void joining the two runs).
inside = np.zeros(lab.shape, bool)  # air enclosed in the log on its slice (not outside air at a crack mouth)
for z in range(nz):
    inside[:, :, z] = ndi.binary_fill_holes((lab[:, :, z] > 0) & (lab[:, :, z] < 7))
for k in BRIDGE:
    m = new == k
    idx = np.arange(nz, dtype=np.int32)[None, None, :]
    prev = np.where(m, idx, -10 ** 6); np.maximum.accumulate(prev, axis=2, out=prev)
    nxt = np.where(m, idx, 10 ** 6); nxt = np.minimum.accumulate(nxt[:, :, ::-1], axis=2)[:, :, ::-1]
    g = nxt - prev - 1
    air = ((np.isin(new, [0, 4]) & (ct < AIRB)) | ((new == 1) & (ct < AIRW))) & inside
    if k == 5 and case not in SEAM_CRACK:  # the gap under the bark is Background on these logs: no Crack bridged there
        for z in range(nz):
            air[:, :, z] &= ~ndi.binary_dilation(new[:, :, z] == 4, iterations=2)
    fill = (~m) & (g >= 1) & (g <= GAP) & air
    # long gaps: count non-air voxels between prev and nxt (cumulative sum along z)
    cand = (~m) & (g > GAP) & (g <= GAP_LONG) & air
    if cand.any():
        na = np.cumsum(~air, axis=2, dtype=np.int32)
        xs_, ys_, zs_ = np.nonzero(cand)
        pv, nv = prev[xs_, ys_, zs_], nxt[xs_, ys_, zs_]
        bad = na[xs_, ys_, nv - 1] - na[xs_, ys_, pv]
        ok_ = bad == 0
        fill[xs_[ok_], ys_[ok_], zs_[ok_]] = True
        del na
    del prev, nxt, g, m, air, cand
    nf = int(fill.sum())
    if nf:
        for w, c_ in Counter(new[fill].tolist()).items():
            cnt[f"b:{w}->{k}"] += c_
        new[fill] = k
    del fill
ch = new != lab
x, y, z = np.nonzero(ch)
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16),
                    to=new[x, y, z], was=lab[x, y, z])
vox = float(np.prod([float(v) for v in meta["zooms"]])) / 1000
st = dict(case=case, voxels=int(x.size), cm3=round(x.size * vox, 2),
          per=dict(sorted(cnt.items(), key=lambda kv: -kv[1])))
(out / f"{case}.json").write_text(json.dumps(st))
print(json.dumps(st))
# crops: the largest 3D clusters of changed voxels (26-connected, z-dilated by 1 so a 1-slice run joins its slab)
cl, n = ndi.label(ch, structure=np.ones((3, 3, 3)))
if n:
    sizes = ndi.sum(ch, cl, range(1, n + 1))
    top = np.argsort(-sizes)[:16] + 1
    objs = ndi.find_objects(cl)
    nc = min(len(top), 8); nr = 3 * ((len(top) + 7) // 8)
    fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 4 * nr), squeeze=False)
    for a_ in axs.ravel(): a_.axis("off")
    for j, k in enumerate(top):
        sl = objs[k - 1]
        zz = np.nonzero((cl[sl] == k).any((0, 1)))[0] + sl[2].start
        zc = int(zz[len(zz) // 2])
        cx, cy = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
        h = max(30, (sl[0].stop - sl[0].start) // 2 + 8, (sl[1].stop - sl[1].start) // 2 + 8)
        bx = slice(max(cx - h, 0), cx + h); by = slice(max(cy - h, 0), cy + h)
        rr, cc = 3 * (j // 8), j % 8
        show(axs[rr, cc], ct[bx, by, zc], lab[bx, by, zc - 1], f"z{zc - 1} {int(sizes[k - 1])} vox")
        show(axs[rr + 1, cc], ct[bx, by, zc], lab[bx, by, zc], f"z{zc} before")
        show(axs[rr + 2, cc], ct[bx, by, zc], new[bx, by, zc], f"z{zc} after")
    fig.tight_layout(); fig.savefig(out / f"{case}_crops.png", dpi=55); plt.close(fig)
