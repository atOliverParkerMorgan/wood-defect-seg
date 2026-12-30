"""Round 13: held-out disagreements of one log as blind A/B tiles, plus the voxels of each piece. Changes nothing.

A piece is a connected region (after a 3x3x3 opening) where the label and the stem-grouped CV model differ in one class
pair. A tile shows the CT, then outcome A and outcome B (label and model in random order, key kept apart), in the
cross-section and in the plane along the log through the piece; the dotted yellow line is the piece.
python blind13.py CASE OUT  (LABELS, PRED env) -> OUT/CASE/pNN.png, CASE/items.json (no sides), CASE_key.json, CASE_vox.npz
"""
import json, os, sys, time, zlib
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T0 = time.time()
NAMES = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"]
RGB = {2: (1, .55, 0), 3: (.1, .85, .1), 4: (0, .75, .75), 5: (1, .1, .1), 6: (1, 0, 1), 7: (.5, .5, .5)}
S26 = np.ones((3, 3, 3), bool)
PER, CAP = 6, 42
case, out = sys.argv[1], Path(sys.argv[2])
(out / case).mkdir(parents=True, exist_ok=True)
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
vox = float(np.prod(sp))


def wanted(a, b, mm3, half):
    """Which pairs are worth a look: the per-log bark conventions and the author's DUB_36/DUB_13 rulings are not."""
    s = {a, b}
    if case == "DUB_36" and s in ({3, 5}, {0, 3}) or case == "DUB_13" and a == 5 and b in (0, 3):
        return False
    if s == {1, 2} or s == {2, 4}:
        return mm3 >= 400 and half >= 1.5
    if s == {1, 4}:
        return mm3 >= 3000 and half >= 3.0
    if 3 in s:
        return mm3 >= 100
    if 5 in s or 6 in s:
        return mm3 >= 60 and half >= 1.0
    return mm3 >= 800 and half >= 2.0


ci = nib.load(meta["ct"]); pi = nib.load(os.environ["PRED"])
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(ci.dataobj).astype(np.int16)
p0 = np.asarray(pi.dataobj).astype(np.uint8)
oz = int(np.rint(np.linalg.inv(ci.affine) @ np.r_[pi.affine[:3, 3], 1])[2])
pred = np.full(lab.shape, 7, np.uint8); pred[:, :, oz:oz + p0.shape[2]] = p0; del p0
mat = (lab > 0) & (lab < 7)
w = [np.nonzero(mat.any(a))[0] for a in ((1, 2), (0, 2), (0, 1))]; del mat
o = np.array([max(w[0][0] - 3, 0), max(w[1][0] - 3, 0), w[2][0]])
bx = (slice(o[0], w[0][-1] + 4), slice(o[1], w[1][-1] + 4), slice(o[2], w[2][-1] + 1))
lab, ct, pred = (np.ascontiguousarray(v[bx].transpose(2, 0, 1)) for v in (lab, ct, pred))
wood = float(np.median(ct[::8][lab[::8] == 1]))
dis = (lab != pred) & (lab != 7) & (pred != 7) & ~((lab < 2) & (pred < 2))
dis = ndi.binary_opening(dis, S26)
pair = np.where(dis, lab * 8 + pred, 0).astype(np.uint8); del dis
cnt = np.bincount(pair.ravel(), minlength=64)
rec = []
for pv in np.nonzero(cnt)[0]:
    a, b = int(pv) // 8, int(pv) % 8
    if pv == 0 or cnt[pv] * vox < 60:
        continue
    cl, n = ndi.label(pair == pv, S26)
    sz = np.bincount(cl.ravel(), minlength=n + 1) * vox
    objs = ndi.find_objects(cl)
    for i in np.nonzero(sz[1:] >= 60)[0] + 1:
        if not wanted(a, b, sz[i], 99):
            continue
        s = objs[i - 1]; q = cl[s] == i
        half = float(ndi.distance_transform_edt(np.pad(q, 1), sampling=(sp[2], sp[0], sp[1])).max())
        if wanted(a, b, sz[i], half):
            rec.append(dict(a=a, b=b, mm3=float(sz[i]), half=half, s=s, q=q))
    del cl
rec.sort(key=lambda d: -d["mm3"] * d["half"])
n_all, rec = len(rec), rec[:CAP]
rng = np.random.default_rng(zlib.crc32(case.encode()))


def panel(ax, c, l, q, lohi, asp, t):
    ax.imshow(np.clip((c.astype(float) - lohi[0]) / (lohi[1] - lohi[0]), 0, 1), cmap="gray", vmin=0, vmax=1, aspect=asp)
    if l is None:
        if q.any() and not q.all():
            ax.contour(q, [.5], colors="yellow", linewidths=.7, linestyles="dotted")
    else:
        for k, col in RGB.items():
            m = l == k
            if m.any():
                rgba = np.zeros(m.shape + (4,)); rgba[m] = (*col, .22); ax.imshow(rgba, aspect=asp, interpolation="nearest")
                if not m.all():
                    ax.contour(m, [.5], colors=[col], linewidths=1.0)
    ax.set_title(t, fontsize=8); ax.set_xticks([]); ax.set_yticks([])


items, key, V = [], {}, {}
for pg in range(0, len(rec), PER):
    it = rec[pg:pg + PER]
    fig, axs = plt.subplots(len(it), 6, figsize=(19, 3.3 * len(it)), squeeze=False)
    for j, d in enumerate(it):
        n = pg + j; s, q = d["s"], d["q"]
        z = int(np.argmax(q.sum((1, 2)))); px, py = np.nonzero(q[z])
        k = int(np.argmin((px - px.mean()) ** 2 + (py - py.mean()) ** 2))
        x, y, z = int(px[k]) + s[1].start, int(py[k]) + s[2].start, z + s[0].start
        h = int(np.clip(max(np.ptp(px), np.ptp(py)) / 2 + 22, 32, 95)); hz = int(np.clip(q.shape[0] / 2 + 45, 70, 220))
        zc = (s[0].start + s[0].stop) // 2
        full = np.zeros(lab.shape[1:], bool); full[s[1], s[2]] = q[z - s[0].start]
        wx, wy, wz = slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h), slice(max(zc - hz, 0), zc + hz)
        pl = np.zeros((lab.shape[0], lab.shape[1]), bool); pl[s[0], s[1]] = q[:, :, y - s[2].start]
        win = (wood - 250, wood + 450) if {d["a"], d["b"]} == {1, 2} else (-1000, 250)
        flip = bool(rng.integers(2)); vA, vB = (pred, lab) if flip else (lab, pred)
        for c0, (cc, qq, la, lb, asp, nm) in ((0, (ct[z, wx, wy], full[wx, wy], vA[z, wx, wy], vB[z, wx, wy], 1.0, f"#{n} {case} z{z + o[2]}")),
                                              (3, (ct[wz, wx, y].T, pl[wz, wx].T, vA[wz, wx, y].T, vB[wz, wx, y].T, sp[0] / sp[2],
                                                   f"along log z{wz.start + o[2]}-{min(wz.stop, lab.shape[0]) + o[2]}"))):
            panel(axs[j, c0], cc, None, qq, win, asp, nm); panel(axs[j, c0 + 1], cc, la, qq, win, asp, "A"); panel(axs[j, c0 + 2], cc, lb, qq, win, asp, "B")
        cA, cB = (d["b"], d["a"]) if flip else (d["a"], d["b"])
        c = ct[s][q]
        items.append(dict(id=f"{case}#{n}", image=f"p{pg // PER:02d}.png", z=z + int(o[2]), zr=[s[0].start + int(o[2]), s[0].stop - 1 + int(o[2])],
                          x=x + int(o[0]), y=y + int(o[1]), mm3=round(d["mm3"]), half_mm=round(d["half"], 1), A=NAMES[cA], B=NAMES[cB],
                          ct=round(float(np.median(c))), wood_ct=round(wood)))
        key[f"{case}#{n}"] = dict(label="B" if flip else "A", was=d["a"], model=d["b"])
        zz, xx, yy = np.nonzero(q)
        V[f"p{n}"] = np.stack([xx + s[1].start + o[0], yy + s[2].start + o[1], zz + s[0].start + o[2]], 1).astype(np.uint16)
    fig.tight_layout(); fig.savefig(out / case / f"p{pg // PER:02d}.png", dpi=58); plt.close(fig)
(out / case / "items.json").write_text("[\n" + ",\n".join(json.dumps(i) for i in items) + "\n]\n")
(out / f"{case}_key.json").write_text(json.dumps(key)); np.savez_compressed(out / f"{case}_vox.npz", **V)
print(case, "ok", round(time.time() - T0), "s", len(items), "of", n_all)
