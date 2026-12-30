"""Round 12 (2026-12-17): local fixes from the image review of all logs, as final-stage voxel edits (cluster).

ops (configs in a JSON list, one log per run):
  relabel    voxels of classes `from` in the box -> `to` (optional ct_lt / ct_gt, near: {cls, r} in plane,
             outside: {cls, r}: not inside those classes closed per slice)
  air_to     air (CT < thr) labelled `from` in the box, inside the log closed by `close` iterations, 3-D connected
             (through the new voxels) to class `connect` in the box -> `to`
  hull_fill  per slice, inside the convex hull of classes `ref` in the box, voxels of `from` -> `to`
  fill_holes per slice, holes of class `cls` in the box labelled `from` -> `cls`
  touch_to   pieces of classes `from` (26-connected, in the box) that touch class `to` -> `to`
  close_fill per slice, classes `ref` closed with a disk of radius `r` and holes filled; voxels of `from` inside -> `to`
  to_neighbours  voxels of `from` (optionally ct_gt / ct_lt) take the most common other class of their 3x3 in-plane
             neighbours, repeated until none is left (up to 20 passes; never 0 when tissue is around)
  shallow    per slice, 8-connected pieces of `from` that come within 2 voxels of Bark and reach no deeper than `dmax`
             mm under the outline (a seam or gap label, not a radial crack, which runs deeper): voxels with CT <
             `air_ct` (default -400) -> 0 (Background), the rest take their neighbours' class (as to_neighbours)
  slices     every voxel of slices z0..z1 -> `to` (7: Ignore)
box = [x0, x1, y0, y1, z0, z1], end-inclusive. Instead of a box: "z": [z0, z1] with "a": [a0, a1] (degrees, polar.py
angles, may wrap past 360) and optional "d": [d0, d1] (mm under the outline): every op then sees only that polar
region (also allowed together with a box).
python local_fix.py CASE OPS_JSON OUT_DIR    (LABELS env overrides the build's labels)
"""
import json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from view import show  # noqa: E402
from polar import unwrap, NA  # noqa: E402

case, opsf, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
ops = [o for o in json.loads(opsf.read_text()) if o["case"] == case]
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
lab0 = np.asarray(nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
lab = lab0.copy()
nx, ny, nz = lab.shape
SP = float(meta["zooms"][0])
out.mkdir(parents=True, exist_ok=True)
rep = []
for o in ops:
    if o["op"] == "slices" or "box" not in o:
        z0, z1 = o["z"]
        sl = (slice(0, nx), slice(0, ny), slice(z0, z1 + 1))
    else:
        x0, x1, y0, y1, z0, z1 = o["box"]
        sl = (slice(x0, x1 + 1), slice(y0, y1 + 1), slice(z0, z1 + 1))
    L = lab[sl]; C = ct[sl]
    before = L.copy()
    fr = np.isin(L, o.get("from", [0, 1, 2, 3, 4, 5, 6]))
    DEP = None
    if "a" in o or o["op"] == "shallow":
        a0, a1 = o.get("a", [0, 360]); d0, d1 = o.get("d", [-5, 999])
        DEP = np.zeros(L.shape, np.float32); CXY = {}
        xg, yg = np.mgrid[sl[0].start or 0:(sl[0].stop or nx), sl[1].start or 0:(sl[1].stop or ny)]
        for k in range(L.shape[2]):
            z = (sl[2].start or 0) + k
            _, _, (cx, cy, rout, _) = unwrap(ct[:, :, z], lab0[:, :, z], SP)
            ang = np.degrees(np.arctan2(yg - cy, xg - cx)) % 360
            inr = ((ang - a0) % 360) <= ((a1 - a0) % 360 or 360)
            dep = (rout[(np.round(ang / 360 * NA).astype(int)) % NA] - np.hypot(xg - cx, yg - cy)) * SP
            DEP[:, :, k] = dep
            CXY[k] = (cx - (sl[0].start or 0), cy - (sl[1].start or 0))
            fr[:, :, k] &= inr & (dep >= d0) & (dep <= d1)
    if o["op"] == "relabel":
        m = fr
        if "near" in o:  # only within r voxels (in plane) of the classes `cls`
            nb = np.isin(L, o["near"]["cls"])
            st2 = np.zeros((3, 3, 1), bool); st2[:, :, 0] = True
            m &= ndi.binary_dilation(nb, structure=st2, iterations=o["near"]["r"])
        if "outside" in o:  # only outside the classes `cls` closed per slice with a disk of radius r (not in a crack inside them)
            rr = int(o["outside"]["r"]); yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]; disk = xx ** 2 + yy ** 2 <= rr * rr
            for k in range(L.shape[2]):
                t = np.pad(np.isin(L[:, :, k], o["outside"]["cls"]), rr)
                m[:, :, k] &= ~ndi.binary_fill_holes(ndi.binary_closing(t, structure=disk))[rr:-rr, rr:-rr]
        if "ct_lt" in o: m &= C < o["ct_lt"]
        if "ct_gt" in o: m &= C > o["ct_gt"]
        if "min_size" in o:   # only 3-D components of `from` at least this many voxels
            cl, n = ndi.label(m)
            sz = ndi.sum(np.ones_like(cl), cl, range(1, n + 1))
            m = np.isin(cl, 1 + np.nonzero(sz >= o["min_size"])[0])
        L[m] = o["to"]
    elif o["op"] == "air_to":
        inside = np.zeros_like(fr)
        for k in range(L.shape[2]):
            full = (lab[:, :, sl[2]][:, :, k] > 0) & (lab[:, :, sl[2]][:, :, k] < 7)
            full = ndi.binary_fill_holes(ndi.binary_closing(full, iterations=o.get("close", 3)))
            inside[:, :, k] = full[sl[0], sl[1]]
        cand = fr & (C < o["thr"]) & inside
        seed = L == o["connect"]
        cl, n = ndi.label(cand | seed, structure=np.ones((3, 3, 3)))
        keep = np.unique(cl[seed]); keep = keep[keep > 0]
        L[cand & np.isin(cl, keep)] = o["to"]
    elif o["op"] == "hull_fill":
        for k in range(L.shape[2]):
            r = np.isin(L[:, :, k], o["ref"])
            if r.sum() < 10:
                continue
            h = convex_hull_image(r)
            L[:, :, k][h & fr[:, :, k]] = o["to"]
    elif o["op"] == "fill_holes":
        for k in range(L.shape[2]):
            f = ndi.binary_fill_holes(L[:, :, k] == o["cls"])
            L[:, :, k][f & fr[:, :, k]] = o["cls"]
    elif o["op"] == "close_fill":
        # per slice: the classes `ref` closed (disk of radius `r`) and their holes filled; voxels of `from` inside -> `to`
        rr = int(o.get("r", 4)); yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]; disk = xx ** 2 + yy ** 2 <= rr * rr
        for k in range(L.shape[2]):
            r = np.isin(L[:, :, k], o["ref"])
            if r.sum() < 10:
                continue
            h = ndi.binary_fill_holes(ndi.binary_closing(np.pad(r, rr), structure=disk))[rr:-rr, rr:-rr]
            L[:, :, k][h & ~r & fr[:, :, k]] = o["to"]
    elif o["op"] == "touch_to":
        # 26-connected pieces of classes `from` in the box that touch class `to` -> `to` (one object, one class)
        cl, n = ndi.label(fr, structure=np.ones((3, 3, 3)))
        near = ndi.binary_dilation(L == o["to"], structure=np.ones((3, 3, 3)))
        keep = np.unique(cl[near & fr]); keep = keep[keep > 0]
        L[np.isin(cl, keep)] = o["to"]
    elif o["op"] in ("to_neighbours", "shallow"):
        m = fr.copy()
        if o["op"] == "shallow":
            allf = np.isin(L, o["from"])
            m[:] = False
            for k in range(L.shape[2]):
                cl2, n2 = ndi.label(allf[:, :, k], structure=np.ones((3, 3)))
                if not n2:
                    continue
                nearb = ndi.binary_dilation(L[:, :, k] == 4, iterations=2)
                frk, dk, mk = fr[:, :, k], DEP[:, :, k], m[:, :, k]
                for q, ob in enumerate(ndi.find_objects(cl2), start=1):
                    pq = cl2[ob] == q
                    if not ((pq & frk[ob]).any() and (pq & nearb[ob]).any() and dk[ob][pq].max() <= o["dmax"]):
                        continue
                    px, py = np.nonzero(pq); px = px + ob[0].start; py = py + ob[1].start
                    if px.size >= 4:    # a radial line (a check from the surface) is kept: only pieces lying along the rim
                        u, sv, vt = np.linalg.svd(np.stack([px - px.mean(), py - py.mean()], 1), full_matrices=False)
                        rad = np.array([px.mean() - CXY[k][0], py.mean() - CXY[k][1]]); rad /= np.linalg.norm(rad) + 1e-9
                        if sv[0] > 1.5 * sv[1] and abs(float(vt[0] @ rad)) > 0.6:
                            continue
                    if "line_only" in o:   # only thin lines along the rim (the seam); compact blobs (galleries) are kept
                        if px.size < 4:
                            continue
                        pr = np.stack([px - px.mean(), py - py.mean()], 1) @ vt[0]
                        ext = float(pr.max() - pr.min()) + 1
                        if ext < 8 or px.size / ext > o["line_only"]:
                            continue
                    mk[ob] |= pq & frk[ob]
            air = m & (C < o.get("air_ct", -400))
            L[air] = 0; m &= ~air
        if "ct_gt" in o: m &= C > o["ct_gt"]
        if "ct_lt" in o: m &= C < o["ct_lt"]
        for _ in range(20):
            if not m.any():
                break
            votes = np.zeros((8,) + L.shape, np.int16)
            for c in range(8):
                v = ((L == c) & ~m).astype(np.int16)
                votes[c] = ndi.convolve(v, np.ones((3, 3, 1), np.int16), mode="constant")
            votes[7] = 0
            tissue = votes[1:7].sum(0) > 0
            votes[0] = np.where(tissue, 0, votes[0])
            best = votes.argmax(0); ok = m & (votes.max(0) > 0)
            L[ok] = best[ok]; m &= ~ok
    elif o["op"] == "slices":
        L[:] = o["to"]
    lab[sl] = L
    ch = before != L
    rec = dict(id=o["id"], op=o["op"], changed=int(ch.sum()),
               by=[[int(a), int(b), int(n)] for (a, b), n in
                   zip(*np.unique(np.stack([before[ch], L[ch]], 1), axis=0, return_counts=True))] if ch.any() else [])
    rep.append(rec)
    print(rec)
    if o["op"] != "slices" and ch.any():
        zc = int(np.argmax(ch.sum((0, 1)))) + sl[2].start
        xs = np.nonzero(ch.any((1, 2)))[0]; cx = int(xs[len(xs) // 2]) + sl[0].start
        pad = 40
        bx = slice(max(sl[0].start - pad, 0), min(sl[0].stop + pad, nx)); by = slice(max(sl[1].start - pad, 0), min(sl[1].stop + pad, ny))
        bz = slice(max(sl[2].start - 60, 0), min(sl[2].stop + 60, nz))
        fig, axs = plt.subplots(2, 3, figsize=(18, 11))
        show(axs[0, 0], ct[bx, by, zc], None, f"{case} {o['id']} z{zc} CT")
        show(axs[0, 1], ct[bx, by, zc], lab0[bx, by, zc], "before")
        show(axs[0, 2], ct[bx, by, zc], lab[bx, by, zc], "after")
        show(axs[1, 0], ct[cx, by, bz].T, None, f"plane x={cx} (rows z, cols y)")
        show(axs[1, 1], ct[cx, by, bz].T, lab0[cx, by, bz].T, "before")
        show(axs[1, 2], ct[cx, by, bz].T, lab[cx, by, bz].T, "after")
        fig.tight_layout(); fig.savefig(out / f"{case}_{o['id']}.png", dpi=60); plt.close(fig)
ch = lab != lab0
x, y, z = np.nonzero(ch)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.int16), y=y.astype(np.int16), z=z.astype(np.int16),
                    to=lab[ch], was=lab0[ch])
(out / f"{case}.json").write_text(json.dumps(rep, indent=1))
print(case, "voxels", int(ch.sum()))
