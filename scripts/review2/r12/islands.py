"""Round 12: enclosed bark islands and knot/rot specks take the class around them (cluster).

  bark island  a 3-D piece of Bark (26-connected) with no voxel within 2 voxels of the outside air. Bark lies on the
               outside of a log; a piece inside the wood or inside an open crack is a mislabel. It takes the
               majority tissue class of its 1-voxel shell (Wood, Knot, Rot, Crack, Insect; Background counts as
               Crack when the shell is mostly air inside the log), when
                 - it is at most ISL_MM3, and
                 - its shell is at least 80 % Wood, or the piece lies at least DEEP_MM under the outline
                   (shallower pieces with a mixed shell can be inner bark cut off by a seam: left alone).
  speck        a 3-D piece of Knot or Rot under SPECK_MM3: takes the majority class of its shell.
Writes OUT/CASE.npz (x, y, z, to, was) and OUT/CASE.json (per piece: kind, size, box, to; skipped pieces with why),
OUT/CASE_crops.png (the largest changed pieces, CT | before | after).   python islands.py CASE OUT   (LABELS env)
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

ISL_MM3, SPECK_MM3, DEEP_MM, AIR = 300.0, 3.0, 5.0, -800
case, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
vox = float(np.prod(sp))
lab0 = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
lab = lab0.copy()
nz = lab.shape[2]
S26 = np.ones((3, 3, 3))
inside = np.zeros(lab.shape, bool)
depth = np.zeros(lab.shape, np.float32)  # in-plane distance to the outside, mm
for z in range(nz):
    l2 = lab0[:, :, z]
    if (l2 == 7).any():
        continue
    inside[:, :, z] = ndi.binary_fill_holes((l2 > 0) & (l2 < 7))
    if inside[:, :, z].any():
        depth[:, :, z] = ndi.distance_transform_edt(inside[:, :, z], sampling=sp[:2])
valid = inside.any((0, 1))
outside = ~inside & valid[None, None, :]
near_out = ndi.binary_dilation(outside, structure=S26, iterations=2)
recs = []


def shell_of(m, s):
    """Slices grown by 1 and the shell mask inside them."""
    g = tuple(slice(max(0, a.start - 1), a.stop + 1) for a in s)
    mm = np.zeros([b.stop - b.start for b in g], bool)
    off = [a.start - b.start for a, b in zip(s, g)]
    mm[off[0]:off[0] + m.shape[0], off[1]:off[1] + m.shape[1], off[2]:off[2] + m.shape[2]] = m
    return g, mm, ndi.binary_dilation(mm, structure=S26) & ~mm


def assign(cls_mask, kind, rule):
    cl, n = ndi.label(cls_mask, structure=S26)
    if not n:
        return
    objs = ndi.find_objects(cl)
    for k in range(1, n + 1):
        s = objs[k - 1]
        m = cl[s] == k
        size = float(m.sum()) * vox
        r = rule(m, s, size)
        if r is None:
            continue
        g, mm, sh = shell_of(m, s)
        rec = dict(kind=kind, mm3=round(size, 1), x=[s[0].start, s[0].stop - 1], y=[s[1].start, s[1].stop - 1],
                   z=[s[2].start, s[2].stop - 1])
        sl = lab0[g][sh]
        sl = sl[(sl != 7) & (sl != lab0[s][m][0])]
        if not sl.size:
            rec["skip"] = "no shell"; recs.append(rec); continue
        cnt = {int(c): int((sl == c).sum()) for c in np.unique(sl)}
        rec["shell"] = cnt
        tissue = {c: v for c, v in cnt.items() if c in (1, 2, 3, 5, 6)}
        tot = sum(cnt.values())
        if not tissue:
            rec["skip"] = "shell air only"; recs.append(rec); continue
        to = max(tissue, key=tissue.get)
        if kind == "bark":
            # background in the shell inside the log = open gap; with a crack in the shell, the piece is in a crack
            if cnt.get(0, 0) / tot > 0.5 and 5 not in tissue:
                rec["skip"] = "mostly background around"; recs.append(rec); continue
            wood_frac = cnt.get(1, 0) / tot
            dmin = float(depth[s][m].min())
            rec["depth_mm"] = round(dmin, 1)
            if not (wood_frac >= 0.8 or dmin >= DEEP_MM):
                rec["skip"] = "shallow, mixed shell (inner bark?)"; recs.append(rec); continue
            if to != 1 and 5 in tissue and cnt.get(0, 0) + tissue[5] > tot / 2:
                to = 5
        rec["to"] = to
        recs.append(rec)
        lab[s][m] = to


def bark_rule(m, s, size):
    if size < 1.0 or size > ISL_MM3 or (near_out[s] & m).any():
        return None
    return True


def speck_rule(m, s, size):
    return True if size < SPECK_MM3 else None


vm = valid[None, None, :]
assign((lab0 == 4) & vm, "bark", bark_rule)
for c, name in ((2, "knot"), (3, "rot")):
    assign((lab0 == c) & vm, name, speck_rule)
ch = lab != lab0
x, y, z = np.nonzero(ch)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16),
                    to=lab[ch], was=lab0[ch])
done = [r for r in recs if "to" in r]
summ = dict(case=case, changed=int(ch.sum()), mm3=round(float(ch.sum()) * vox, 1),
            n={k: sum(1 for r in done if r["kind"] == k) for k in ("bark", "knot", "rot")},
            skipped=sum(1 for r in recs if "skip" in r), pieces=sorted(recs, key=lambda r: -r["mm3"]))
(out / f"{case}.json").write_text(json.dumps(summ, indent=0))
top = sorted([r for r in done if r["kind"] == "bark"], key=lambda r: -r["mm3"])[:6] + \
    sorted([r for r in recs if "skip" in r and r["kind"] == "bark"], key=lambda r: -r["mm3"])[:4]
if top:
    fig, axs = plt.subplots(3, len(top), figsize=(2.6 * len(top), 8), squeeze=False)
    for i, r in enumerate(top):
        zc = (r["z"][0] + r["z"][1]) // 2
        cx, cy = (r["x"][0] + r["x"][1]) // 2, (r["y"][0] + r["y"][1]) // 2
        bx = slice(max(0, cx - 30), cx + 30); by = slice(max(0, cy - 30), cy + 30)
        c2 = ct[bx, by, zc]
        show(axs[0, i], c2, None, f"z{zc} {r['mm3']}mm3 {'->' + str(r['to']) if 'to' in r else 'SKIP'}")
        show(axs[1, i], c2, lab0[bx, by, zc], "before")
        show(axs[2, i], c2, lab[bx, by, zc], "after")
    fig.tight_layout(); fig.savefig(out / f"{case}_crops.png", dpi=70); plt.close(fig)
print(json.dumps({k: v for k, v in summ.items() if k != "pieces"}))
