"""Round 12: common-sense checks of one log's current state (cluster). Lists suspects; changes nothing.

  bark_island  3-D pieces of Bark that do not reach the log's surface (no voxel next to the outside air): bark lies
               on the outside of a log, so a piece of bark inside the wood is a mislabel (or an internal split).
  void         3-D pieces of clear air (CT < -850) inside the log labelled Wood or Background, at least VOID_MM3:
               an open gap in the wood nobody labelled (a crack, a gallery, a cavity).
  speck        3-D pieces of Knot or Rot under SPECK_MM3 (knots and rot are objects of centimetres).
Writes OUT/CASE.json (counts, volumes, the largest pieces with their boxes) and OUT/CASE_crops.png (the largest
bark islands and voids). python sanity.py CASE OUT_DIR   (LABELS env: the current state)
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

VOID_MM3, SPECK_MM3, AIRV = 8.0, 3.0, -850
case, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
vox = float(np.prod(sp))
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
nz = lab.shape[2]
S26 = np.ones((3, 3, 3))
# the log per slice (filled), the outside = not the log
inside = np.zeros(lab.shape, bool)
for z in range(nz):
    l2 = lab[:, :, z]
    if (l2 == 7).any():
        continue
    inside[:, :, z] = ndi.binary_fill_holes((l2 > 0) & (l2 < 7))
valid = inside.any((0, 1))


def pieces(mask, keep_fn, n_top=8):
    cl, n = ndi.label(mask, structure=S26)
    if not n:
        return [], cl, []
    objs = ndi.find_objects(cl)
    sizes = ndi.sum(mask, cl, range(1, n + 1)) * vox
    recs = []
    for k in range(1, n + 1):
        r = keep_fn(k, objs[k - 1], cl, sizes[k - 1])
        if r is not None:
            s = objs[k - 1]
            recs.append(dict(id=k, mm3=round(float(sizes[k - 1]), 1), x=[s[0].start, s[0].stop - 1],
                             y=[s[1].start, s[1].stop - 1], z=[s[2].start, s[2].stop - 1], **(r if isinstance(r, dict) else {})))
    recs.sort(key=lambda r: -r["mm3"])
    return recs, cl, recs[:n_top]


# bark islands: bark pieces with no voxel touching the outside (dilated outside within valid slices)
outside = ~inside & valid[None, None, :]
near_out = ndi.binary_dilation(outside, structure=S26, iterations=2)
bark = (lab == 4) & valid[None, None, :]


def isl(k, s, cl, size):
    if size < 2.0:
        return None
    m = cl[s] == k
    return None if (near_out[s] & m).any() else {}


bark_recs, bark_cl, bark_top = pieces(bark, isl)
# voids: clear air labelled wood or background inside the log
void = inside & (ct < AIRV) & np.isin(lab, [0, 1])


def vd(k, s, cl, size):
    return {} if size >= VOID_MM3 else None


void_recs, void_cl, void_top = pieces(void, vd)
# specks of knot and rot
spk = {}
for c, nm in ((2, "knot"), (3, "rot")):
    r, _, _ = pieces((lab == c), lambda k, s, cl, size: {} if size < SPECK_MM3 else None, 0)
    spk[nm] = dict(n=len(r), mm3=round(sum(x["mm3"] for x in r), 1))
st = dict(case=case,
          bark_island=dict(n=len(bark_recs), cm3=round(sum(r["mm3"] for r in bark_recs) / 1000, 2), top=bark_recs[:15]),
          void=dict(n=len(void_recs), cm3=round(sum(r["mm3"] for r in void_recs) / 1000, 2), top=void_recs[:15]),
          speck=spk)
(out / f"{case}.json").write_text(json.dumps(st))
print(case, "bark islands", st["bark_island"]["n"], st["bark_island"]["cm3"], "voids", st["void"]["n"], st["void"]["cm3"], "specks", spk)
show_list = [("island", r) for r in bark_top[:6]] + [("void", r) for r in void_top[:6]]
if show_list:
    fig, axs = plt.subplots(2, len(show_list), figsize=(3.6 * len(show_list), 7.4), squeeze=False)
    for j, (kind, r) in enumerate(show_list):
        cl = bark_cl if kind == "island" else void_cl
        s = (slice(r["x"][0], r["x"][1] + 1), slice(r["y"][0], r["y"][1] + 1), slice(r["z"][0], r["z"][1] + 1))
        zz = np.nonzero((cl[s] == r["id"]).any((0, 1)))[0]
        zc = int(zz[np.argmax([(cl[s][:, :, q] == r["id"]).sum() for q in zz])]) + r["z"][0]
        cx, cy = (r["x"][0] + r["x"][1]) // 2, (r["y"][0] + r["y"][1]) // 2
        h = max(30, (r["x"][1] - r["x"][0]) // 2 + 10, (r["y"][1] - r["y"][0]) // 2 + 10)
        bx = slice(max(cx - h, 0), cx + h); by = slice(max(cy - h, 0), cy + h)
        show(axs[0, j], ct[bx, by, zc], None, f"{kind} z{zc} {r['mm3']} mm3 z{r['z']}")
        l2 = lab[bx, by, zc].copy()
        if kind == "void":
            l2[void_cl[bx, by, zc] == r["id"]] = 5  # shown red
        show(axs[1, j], ct[bx, by, zc], l2, "labels" + (" (void red)" if kind == "void" else ""))
    fig.tight_layout(); fig.savefig(out / f"{case}_crops.png", dpi=60); plt.close(fig)
