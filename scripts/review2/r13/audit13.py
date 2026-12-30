"""Round 13 (2026-12-23): audit of one log's released labels against the CT and a held-out model. Changes nothing.

runs      voxels whose class differs from both neighbours along an axis while those agree (1-voxel runs), per axis and
          class: frame-to-frame flicker (z) and the same in plane (x, y).
steps     per class, planes z/z+1 where the changed area jumps (>= 150 voxels and >= 4 x the local median).
physics   Crack/Insect pieces without a dark voxel, clear air deep in Healthy wood, Knot/Rot/Crack/Insect specks.
disagree  solid 3-D pieces (left after a 3x3x3 opening) where the stem-grouped CV model, which never saw this log or
          a log of its stem, predicts another class: volume, thickness, extent along the log, CT against the wood.
python audit13.py CASE OUT   (cluster; LABELS, PRED env; writes OUT/CASE.json and OUT/CASE_dNN.png)
"""
import json, os, sys, time
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T0 = time.time()
NAMES = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"]
COL = np.array([(0, 0, 0, 0), (0, 0, 0, 0), (1, .55, 0, .5), (.1, .85, .1, .55), (0, .7, .7, .42), (1, 0, 0, .75),
                (1, 0, 1, .8), (.5, .5, .5, .45)], float)
MIN_MM3 = {2: 60, 3: 40, 4: 150, 5: 25, 6: 15}
S26 = np.ones((3, 3, 3), bool)
case, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
vox = float(np.prod(sp))
li = nib.load(os.environ["LABELS"])
lab = np.asarray(li.dataobj).astype(np.uint8)
ci = nib.load(meta["ct"])
ct = np.asarray(ci.dataobj).astype(np.int16)
pi = nib.load(os.environ["PRED"])
p0 = np.asarray(pi.dataobj).astype(np.uint8)
off = np.rint(np.linalg.inv(ci.affine) @ np.r_[pi.affine[:3, 3], 1])[:3].astype(int)
assert (off >= 0).all() and off[0] == off[1] == 0, off
pred = np.full(lab.shape, 7, np.uint8)
pred[:, :, off[2]:off[2] + p0.shape[2]] = p0
del p0
mat = (lab > 0) & (lab < 7)
xs, ys, zs = (np.nonzero(mat.any(a))[0] for a in ((1, 2), (0, 2), (0, 1)))
o = np.array([max(xs[0] - 3, 0), max(ys[0] - 3, 0), zs[0]])
bx = tuple(slice(int(a), int(b)) for a, b in zip(o, (xs[-1] + 4, ys[-1] + 4, zs[-1] + 1)))
lab, ct, pred = (np.ascontiguousarray(v[bx].transpose(2, 0, 1)) for v in (lab, ct, pred))   # z, x, y
del mat
nz = lab.shape[0]
wood = float(np.median(ct[::8][lab[::8] == 1]))
r = dict(case=case, z0=int(o[2]), nz=nz, wood_hu=wood, pred_offset=int(off[2]),
         classes_cm3={NAMES[k]: round(float(np.count_nonzero(lab == k)) * vox / 1000, 2) for k in range(1, 8)})
# runs
r["runs"] = {}
for ax, nm in ((0, "z"), (1, "x"), (2, "y")):
    v = np.moveaxis(lab, ax, 0)
    m = (v[1:-1] != v[:-2]) & (v[:-2] == v[2:]) & (v[1:-1] != 7) & (v[:-2] != 7)
    mid, nb = v[1:-1][m], v[:-2][m]
    tab = np.bincount(mid.astype(int) * 8 + nb, minlength=64).reshape(8, 8)
    r["runs"][nm] = {f"{NAMES[a]}<{NAMES[b]}": int(tab[a, b]) for a in range(8) for b in range(8) if tab[a, b] >= 50}
    r["runs"][nm]["total"] = int(tab.sum())
# steps
r["steps"] = []
for k in range(2, 7):
    m = lab == k
    d = np.count_nonzero(m[1:] ^ m[:-1], axis=(1, 2)).astype(float)
    for z in range(3, nz - 4):
        loc = np.r_[d[max(z - 10, 0):z], d[z + 1:z + 11]]
        med = max(float(np.median(loc)), 10.0)
        if d[z] >= 150 and d[z] >= 4 * med:
            ch = m[z] ^ m[z + 1]
            cx, cy = (int(np.median(v)) for v in np.nonzero(ch))
            dct = float(np.abs(ct[z][ch].astype(int) - ct[z + 1][ch]).mean())
            r["steps"].append(dict(cls=NAMES[k], z=z + int(o[2]), changed=int(d[z]), median=med, x=cx + int(o[0]),
                                   y=cy + int(o[1]), dct=round(dct)))
r["steps"].sort(key=lambda s: -s["changed"])
# physics
ph = {}
for k in (5, 6):
    cl, n = ndi.label(lab == k, S26)
    if n:
        idx = np.arange(1, n + 1)
        mn, sz = ndi.minimum(ct, cl, idx), np.bincount(cl.ravel(), minlength=n + 1)[1:]
        bad = (mn > wood - 200) & (sz * vox >= 2)
        ph[f"{NAMES[k]}_no_gap"] = dict(n=int(bad.sum()), mm3=round(float(sz[bad].sum() * vox), 1))
        ph[f"{NAMES[k]}_specks"] = int(np.count_nonzero(sz * vox < 1))
    del cl
for k in (2, 3):
    cl, n = ndi.label(lab == k, S26)
    sz = np.bincount(cl.ravel(), minlength=n + 1)[1:] * vox
    ph[f"{NAMES[k]}_specks"] = int(np.count_nonzero(sz < 3))
    del cl
m = (lab == 1) & (ct < -850)
ph["air_in_wood_mm3"] = round(float(np.count_nonzero(m)) * vox, 1)
r["physics"] = ph
# held-out disagreement
rng = np.random.default_rng(0)
dis = (lab != pred) & (lab != 7) & (pred != 7) & ~((lab < 2) & (pred < 2))
dis = ndi.binary_opening(dis, S26)
pair = lab.astype(np.int16) * 8 + pred
rec = []
for pv in np.unique(pair[dis]):
    a, b = int(pv) // 8, int(pv) % 8
    thr = min(MIN_MM3.get(a, 1e9), MIN_MM3.get(b, 1e9))
    m = dis & (pair == pv)
    if np.count_nonzero(m) * vox < thr:
        continue
    cl, n = ndi.label(m, S26)
    sz = np.bincount(cl.ravel(), minlength=n + 1)
    objs = ndi.find_objects(cl)
    for i in np.nonzero(sz[1:] * vox >= thr)[0] + 1:
        s = objs[i - 1]
        q = cl[s] == i
        th = float(ndi.distance_transform_edt(np.pad(q, 1), sampling=(sp[2], sp[0], sp[1])).max())
        zc = int(np.argmax(q.sum((1, 2))))
        px, py = np.nonzero(q[zc])
        j = int(np.argmin((px - px.mean()) ** 2 + (py - py.mean()) ** 2))
        c = ct[s][q]
        rec.append(dict(label=NAMES[a], model=NAMES[b], mm3=round(float(sz[i] * vox), 1), half_mm=round(th, 2),
                        len_mm=round((s[0].stop - s[0].start) * sp[2], 1), z=zc + s[0].start + int(o[2]),
                        x=int(px[j]) + s[1].start + int(o[0]), y=int(py[j]) + s[2].start + int(o[1]),
                        zr=[s[0].start + int(o[2]), s[0].stop - 1 + int(o[2])],
                        ct=round(float(np.median(c))), ct_sd=round(float(c.std())), air=round(float((c < -800).mean()), 2)))
    del cl
rec.sort(key=lambda d: -d["mm3"] * d["half_mm"])
r["n_disagree"], r["disagree"] = len(rec), rec[:120]
r["seconds"] = round(time.time() - T0)
(out / f"{case}.json").write_text(json.dumps(r))
# crops: cross-section and plane along the log, CT | label | held-out model
def im(ax, c, l, t="", asp=1.0):
    ax.imshow(np.clip((c.astype(float) + 1000) / 1100, 0, 1), cmap="gray", vmin=0, vmax=1, aspect=asp)
    if l is not None:
        ax.imshow(COL[l], aspect=asp, interpolation="nearest")
    ax.set_title(t, fontsize=7); ax.set_xticks([]); ax.set_yticks([])
top = rec[:24]
for pg in range(0, len(top), 8):
    it = top[pg:pg + 8]
    fig, axs = plt.subplots(len(it), 6, figsize=(17, 2.9 * len(it)), squeeze=False)
    for row, d in zip(axs, it):
        z, x, y = d["z"] - o[2], d["x"] - o[0], d["y"] - o[1]
        w = (slice(max(x - 45, 0), x + 45), slice(max(y - 45, 0), y + 45))
        zz = slice(max(z - 85, 0), z + 85)
        for j, l in enumerate((None, lab, pred)):
            im(row[j], ct[z][w], None if l is None else l[z][w],
               [f"#{pg + it.index(d)} {case} z{d['z']} x{d['x']} y{d['y']}", f"label {d['label']}", f"model {d['model']} {d['mm3']:.0f}mm3"][j])
            im(row[3 + j], ct[zz, w[0], y].T, None if l is None else l[zz, w[0], y].T,
               [f"along log z{zz.start + o[2]}+, y{d['y']}", "label", "model"][j], asp=sp[0] / sp[2])
    fig.tight_layout(); fig.savefig(out / f"{case}_d{pg // 8}.png", dpi=62); plt.close(fig)
print(case, "ok", round(time.time() - T0), "s", len(rec), "pieces")
