"""Round 12: Crack next to Rot is Rot (the release convention "crack within 2 mm of rot is rot"), re-applied after the
round-12 edits, which moved rot (core envelope, knot/rot gaps) and left crack fragments along it (author 2026-12-18,
DUB_36: "still inconsistent crack vs rot").

  line     (DUB_36 only, more than CORE_MM from the log's axis: its core stays Rot as the author asked) first, per slice: thin Rot (not part of a body at least 5 voxels wide, more than 2 mm from one) in 8-connected
           pieces that touch Crack -> Crack: a crack line that turned green over a stretch (inside a hand-drawn decay
           zone) while it stays red beyond, the CT the same thin gap;
  near     Crack voxels within NEAR_MM in plane (the same slice) of Rot -> Rot;
  pieces   then 26-connected Crack pieces of at most PIECE_MM3 whose 1-voxel shell is at least half Rot -> Rot
           (the specks and short dashes left inside or along a rot channel).
A crack that only passes rot on other slices keeps its class (a 3-D distance turned stretches of plain cracks green).
Writes OUT/CASE.npz (x, y, z, to, was), OUT/CASE.json, OUT/CASE_crops.png.  python rot2mm.py CASE OUT  (LABELS env)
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

NEAR_MM, PIECE_MM3, LONG_MM, LONG_FRAC = 2.0, 30.0, 4.0, 0.6
LINE_CASES, CORE_MM = {"DUB_36"}, 60.0     # the line rule: DUB_36 only, outside its decayed core (the author's "middle all rot")
case, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
vox = float(np.prod(sp))
lab0 = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
lab = lab0.copy()
rot = lab0 == 3
crack = lab0 == 5
stats = {}
if rot.any() and crack.any():
    # distance to rot only inside the bounding box of crack and rot (grown) to keep memory down
    m = rot | crack
    bb = ndi.find_objects(m.astype(np.uint8))[0]
    pad = 12
    bb = tuple(slice(max(0, s.start - pad), s.stop + pad) for s in bb)
    L = lab[bb]
    # line: thin rot on a crack line -> crack
    disk = np.array([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0]], bool)
    nline = 0
    for k in range(L.shape[2] if case in LINE_CASES else 0):
        R = L[:, :, k] == 3
        if not R.any():
            continue
        full = (lab0[:, :, bb[2].start + k] > 0) & (lab0[:, :, bb[2].start + k] < 7)
        if not full.any():
            continue
        cx, cy = ndi.center_of_mass(full)
        gx, gy = np.mgrid[bb[0].start:bb[0].start + R.shape[0], bb[1].start:bb[1].start + R.shape[1]]
        outside = np.hypot((gx - cx) * sp[0], (gy - cy) * sp[1]) > CORE_MM
        if not (R & outside).any():
            continue
        thick = ndi.binary_opening(R, structure=disk)
        far = (ndi.distance_transform_edt(~thick, sampling=sp[:2]) > 2.0) if thick.any() else np.ones_like(R)
        cand = R & far & outside
        if not cand.any():
            continue
        cr = ndi.binary_dilation(L[:, :, k] == 5, structure=np.ones((3, 3)))
        cl2, n2 = ndi.label(cand, structure=np.ones((3, 3)))
        for q, ob in enumerate(ndi.find_objects(cl2), start=1):
            pq = cl2[ob] == q
            if (pq & cr[ob]).any():
                L[:, :, k][ob][pq] = 5; nline += int(pq.sum())
    stats["line"] = nline
    rot = np.zeros_like(rot); rot[bb] = L == 3
    r_ = rot[bb]
    d = np.full(r_.shape, 1e9, np.float32)
    for k in range(r_.shape[2]):          # in plane: a slice's own rot (3-D reached 5 slices along the log)
        if r_[:, :, k].any():
            d[:, :, k] = ndi.distance_transform_edt(~r_[:, :, k], sampling=sp[:2])
    c = L == 5
    near = c & (d <= NEAR_MM)
    L[near] = 3
    stats["near"] = int(near.sum())
    # pieces
    c2 = L == 5
    cl, n = ndi.label(c2, structure=np.ones((3, 3, 3)))
    objs = ndi.find_objects(cl)
    np_, nl = 0, 0
    for q in range(1, n + 1):
        s = objs[q - 1]
        pm = cl[s] == q
        size = float(pm.sum()) * vox
        g = tuple(slice(max(0, a.start - 1), a.stop + 1) for a in s)
        pg = cl[g] == q
        sh = ndi.binary_dilation(pg, structure=np.ones((3, 3, 3))) & ~pg
        shl = L[g][sh]
        shl = shl[(shl != 0) & (shl != 7)]
        rotf = float((shl == 3).mean()) if shl.size else 0.0
        if size <= PIECE_MM3 and rotf >= 0.5:
            L[s][pm] = 3; np_ += int(pm.sum()); continue
    stats.update(pieces=np_, long=nl)
ch = lab != lab0
x, y, z = np.nonzero(ch)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16),
                    to=lab[ch], was=lab0[ch])
summ = dict(case=case, changed=int(ch.sum()), mm3=round(float(ch.sum()) * vox, 1), **stats)
(out / f"{case}.json").write_text(json.dumps(summ))
if ch.any():
    per = ch.sum((0, 1))
    zs = sorted(np.argsort(-per)[:5])
    fig, axs = plt.subplots(3, len(zs), figsize=(3.4 * len(zs), 10), squeeze=False)
    for i, zc in enumerate(zs):
        xs_, ys_ = np.nonzero(ch[:, :, zc]); cx, cy = int(np.median(xs_)), int(np.median(ys_))
        bx = slice(max(0, cx - 45), cx + 45); by = slice(max(0, cy - 45), cy + 45)
        show(axs[0, i], ct[bx, by, zc], None, f"z{zc} +{per[zc]}")
        show(axs[1, i], ct[bx, by, zc], lab0[bx, by, zc], "before")
        show(axs[2, i], ct[bx, by, zc], lab[bx, by, zc], "after")
    fig.tight_layout(); fig.savefig(out / f"{case}_crops.png", dpi=70); plt.close(fig)
print(json.dumps(summ))
