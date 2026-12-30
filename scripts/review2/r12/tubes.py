"""Round 12: galleries that run along the log, labelled Crack or Rot, become Insect (cluster).

Review C9/C10 (DUB_23) and A13 (DUB_14): round dark holes 2-7 mm across that continue over many slices (a larval
tunnel along the grain) are red on some logs or slices, green on others, magenta elsewhere. A 3-D piece of the
classes {Crack, Rot, Insect} (26-connected) is a tunnel when
  - it spans at least MIN_Z slices and at most MAX_CM3;
  - on at least 70 % of its slices its cross-section is one compact blob: area AREA_MM2 and the ratio of the
    principal axes at most MAX_AR (a crack is a line);
  - it is open: median CT < AIR;
  - it is not inside decay or a knot: at most 30 % of its 2-voxel shell is Rot or Knot (rot pockets in a rotten core
    or in a dead knot stay Rot).
Its Crack and Rot voxels become Insect. Writes OUT/CASE.npz (x, y, z, to, was), OUT/CASE.json, OUT/CASE_crops.png.
python tubes.py CASE OUT   (LABELS env; CLASSES=3,5 groups only Crack and Rot, so a tunnel that joins seam galleries
is still found: pass 4, DUB_18 z770-850 at 326 deg was Crack, then Rot, then Insect)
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

MIN_Z, MAX_CM3, AREA_MM2, MAX_AR, AIR = 12, 3.0, (2.0, 40.0), 2.2, -600
case, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
vox = float(np.prod(sp)); pix = sp[0] * sp[1]
lab0 = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
lab = lab0.copy()
m = np.isin(lab0, [int(c) for c in os.environ.get("CLASSES", "3,5,6").split(",")])
cl, n = ndi.label(m, structure=np.ones((3, 3, 3)))
objs = ndi.find_objects(cl)
recs = []
for q in range(1, n + 1):
    s = objs[q - 1]
    nzs = s[2].stop - s[2].start
    if nzs < MIN_Z:
        continue
    pm = cl[s] == q
    nv = int(pm.sum())
    if nv * vox / 1000 > MAX_CM3:
        continue
    cls_in = lab0[s][pm]
    if not np.isin(cls_in, [3, 5]).any():
        continue
    if np.median(ct[s][pm]) >= AIR:
        continue
    good = tot = 0
    for k in range(nzs):
        sl2 = pm[:, :, k]
        if not sl2.any():
            continue
        tot += 1
        b, nb = ndi.label(sl2, structure=np.ones((3, 3)))
        if nb != 1:
            continue
        area = sl2.sum() * pix
        if not (AREA_MM2[0] <= area <= AREA_MM2[1]):
            continue
        px, py = np.nonzero(sl2)
        if px.size < 3:
            continue
        ev = np.linalg.eigvalsh(np.cov(np.stack([px, py])) + 1e-6 * np.eye(2))
        if np.sqrt(ev[1] / max(ev[0], 1e-6)) <= MAX_AR:
            good += 1
    if tot == 0 or good / tot < 0.7:
        continue
    g = tuple(slice(max(0, a.start - 2), a.stop + 2) for a in s)
    pg = cl[g] == q
    sh = ndi.binary_dilation(pg, structure=np.ones((3, 3, 3)), iterations=2) & ~pg
    rotf = float(np.isin(lab0[g][sh], [2, 3]).mean()) if sh.any() else 0.0
    rec = dict(id=q, cm3=round(nv * vox / 1000, 3), z=[s[2].start, s[2].stop - 1], x=[s[0].start, s[0].stop - 1],
               y=[s[1].start, s[1].stop - 1], round_frac=round(good / tot, 2), rot_shell=round(rotf, 2),
               was={int(c): int((cls_in == c).sum()) for c in np.unique(cls_in)})
    if rotf > 0.3:
        rec["skip"] = "in rot or knot"; recs.append(rec); continue
    sub = lab[s]
    sub[pm & np.isin(sub, [3, 5])] = 6
    recs.append(rec)
ch = lab != lab0
x, y, z = np.nonzero(ch)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16),
                    to=lab[ch], was=lab0[ch])
summ = dict(case=case, changed=int(ch.sum()), cm3=round(float(ch.sum()) * vox / 1000, 3),
            n=sum(1 for r in recs if "skip" not in r), skipped=sum(1 for r in recs if "skip" in r),
            pieces=sorted(recs, key=lambda r: -r["cm3"]))
(out / f"{case}.json").write_text(json.dumps(summ, indent=0))
top = [r for r in summ["pieces"]][:8]
if top:
    fig, axs = plt.subplots(3, len(top), figsize=(2.8 * len(top), 9), squeeze=False)
    for i, r in enumerate(top):
        zc = (r["z"][0] + r["z"][1]) // 2; cx = (r["x"][0] + r["x"][1]) // 2; cy = (r["y"][0] + r["y"][1]) // 2
        bx = slice(max(0, cx - 30), cx + 30); by = slice(max(0, cy - 30), cy + 30)
        bz = slice(max(0, r["z"][0] - 20), r["z"][1] + 20)
        show(axs[0, i], ct[bx, by, zc], lab0[bx, by, zc], f"z{zc} {r['cm3']}cm3 {r.get('skip', '->6')}")
        show(axs[1, i], ct[cx, by, bz], lab0[cx, by, bz], f"x{cx} before")
        show(axs[2, i], ct[cx, by, bz], lab[cx, by, bz], "after")
    fig.tight_layout(); fig.savefig(out / f"{case}_crops.png", dpi=70); plt.close(fig)
print(json.dumps({k: v for k, v in summ.items() if k != "pieces"}))
