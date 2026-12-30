"""Round 12 (2026-12-17): bark re-decided in given regions of a log (angle x slice), from the log's own bark around them.

The image review of all logs found blocks of slices where the bark differs from the slices around it while the CT
does not (per-frame drawings): a thicker or thinner block (DUB_30 z1346-1384, DUB_14, DUB_21, DUB_16), bark missing
on a block (DUB_39, DUB_2) or present on a few slices of a bare stretch (DUB_25, DUB_24), patchy bark (DUB_30 0-40 deg).
For each region (z0..z1, a0..a1 deg) the slices within REF slices around it at the same angles are the reference:
  depth:    the bark's depth in the region follows the reference: per angle the median depth of the reference bark
            just before and just after, interpolated along z (only where it differs by > 1.5 mm)
  presence: per column (angle, slice) bark or not by the nearest of the two centroids (bark, bare reference columns)
            of the CT profile 0-12 mm under the outline (1 mm bins, standardised), smoothed (median 31 slices x 2 deg);
            new bark gets the reference depth
  both:     presence, then depth
  clear:    no bark in the region (bark on bare wood over a block of slices)
  optional "force": true with presence/both: bark everywhere in the region (when the CT clearly shows it all across)
  optional "depth_mm": the depth target is this value instead of the reference
python bark_region.py CASE REGIONS_JSON OUT_DIR     (LABELS env overrides the build's labels)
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
from polar import unwrap  # noqa: E402
from view import show  # noqa: E402

NA, REF, AIR = 1440, 150, -800
case, rf, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
regs = [r for r in json.loads(rf.read_text()) if r["case"] == case]
root = Path("data/annotation/cases") / case
meta = json.loads((root / "meta.json").read_text())
sp = [float(v) for v in meta["zooms"]]
lab0 = np.asarray(nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))).dataobj).astype(np.uint8)
ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
lab = lab0.copy()
nx, ny, nz = lab.shape
valid = [z for z in range(nz) if (lab0[:, :, z] == 7).mean() < 0.2 and ((lab0[:, :, z] > 0) & (lab0[:, :, z] < 7)).sum() > 5000]
vz0, vz1 = valid[0], valid[-1]
out.mkdir(parents=True, exist_ok=True)
X, Yg = np.mgrid[0:nx, 0:ny]
rep = []
for R in regs:
    z0, z1, a0, a1, mode = R["z"][0], R["z"][1], R["a"][0], R["a"][1], R["mode"]
    za, zb = max(z0 - REF, vz0 + 5), min(z1 + REF, vz1 - 5)
    Z = np.arange(za, zb + 1)
    cols = (np.arange(int(a0 * 4), int(a1 * 4) + 1)) % NA
    d = np.zeros((len(Z), len(cols)), np.float32); prof = np.zeros((len(Z), len(cols), 12), np.float32); geo = {}
    for i, z in enumerate(Z):
        c, ll, g = unwrap(ct[:, :, z], lab[:, :, z], sp[0])
        geo[z] = g
        dep = np.arange(c.shape[0]) * 0.5 * sp[0]
        bk = ll[:, cols] == 4
        d[i] = np.where(bk.any(0), dep[bk.shape[0] - 1 - np.argmax(bk[::-1], 0)], 0)
        for k in range(12):
            s = (dep >= k) & (dep < k + 1)
            prof[i, :, k] = c[s][:, cols].mean(0)
    inr = (Z >= z0) & (Z <= z1)
    ref = ~((Z >= z0 - 5) & (Z <= z1 + 5))
    pres = d > 0
    newp = pres.copy()
    info = dict(R, ref_bark=int(pres[ref].sum()), ref_bare=int((~pres[ref]).sum()))
    if mode in ("presence", "both"):
        P = prof[ref].reshape(-1, 12); pr = pres[ref].reshape(-1)
        mu, sd = P.mean(0), P.std(0) + 1
        cb, cw = ((P[pr] - mu) / sd).mean(0), ((P[~pr] - mu) / sd).mean(0)
        Q = (prof[inr] - mu) / sd
        isb = np.linalg.norm(Q - cb, axis=-1) < np.linalg.norm(Q - cw, axis=-1)
        # held-out check on the reference: accuracy of the same rule
        Pr = (P - mu) / sd
        acc = float(((np.linalg.norm(Pr - cb, axis=-1) < np.linalg.norm(Pr - cw, axis=-1)) == pr).mean())
        isb = ndi.median_filter(isb.astype(np.uint8), size=(31, 9), mode="nearest") > 0
        share = pr.mean()
        if share > 0.95 or share < 0.05:     # the reference is (almost) one class: the region follows it
            isb[:] = share > 0.5
        if R.get("force"):           # the CT shows bark all across the region (checked by eye): fill it
            isb[:] = True
        if R.get("add_only"):
            isb |= pres[inr]
        info.update(ref_acc=round(acc, 3), region_bark_before=round(float(pres[inr].mean()), 3),
                    region_bark_after=round(float(isb.mean()), 3))
        newp[inr] = isb
    if mode == "clear":
        newp[inr] = False
        info.update(region_bark_before=round(float(pres[inr].mean()), 3), region_bark_after=0.0)
    # reference depth per angle: median of reference bark just before / after the region, interpolated
    before = (Z < z0 - 5) & (Z >= z0 - 40); after = (Z > z1 + 5) & (Z <= z1 + 40)
    def med(sel):
        v = np.where(pres[sel], d[sel], np.nan)
        return np.nanmedian(v, 0) if sel.any() else np.full(len(cols), np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mb, ma = med(before), med(after)
        allm = np.nanmedian(np.where(pres[ref], d[ref], np.nan), 0)
    mb = np.where(np.isnan(mb), ma, mb); ma = np.where(np.isnan(ma), mb, ma)
    mb = np.where(np.isnan(mb), allm, mb); ma = np.where(np.isnan(ma), allm, ma)
    fill = np.nanmedian(allm) if np.isfinite(allm).any() else 8.0
    mb = np.nan_to_num(mb, nan=fill); ma = np.nan_to_num(ma, nan=fill)
    mb = ndi.median_filter(mb, 9, mode="nearest"); ma = ndi.median_filter(ma, 9, mode="nearest")
    t = ((Z - z0) / max(z1 - z0, 1)).clip(0, 1)[:, None]
    refd = (1 - t) * mb[None] + t * ma[None]
    if "depth_mm" in R:
        refd = np.full_like(refd, float(R["depth_mm"]))
    target = d.copy()
    if mode in ("depth", "both"):
        dif = newp & (np.abs(d - refd) > 1.5)
        target = np.where(inr[:, None] & dif, refd, target)
    newbark = inr[:, None] & newp & ~pres
    target = np.where(newbark, refd, target)
    target = np.where(inr[:, None] & ~newp, 0, target)
    change = inr[:, None] & ((target != d) | (newp != pres))
    n_w = n_b = 0
    for i in np.nonzero(change.any(1))[0]:
        z = int(Z[i]); cx, cy, rout, th = geo[z]
        ang = (np.round(np.arctan2(Yg - cy, X - cx) / (2 * np.pi) * NA).astype(int)) % NA
        colmap = np.full(NA, -1); colmap[cols] = np.arange(len(cols))
        ci = colmap[ang]
        sel = (ci >= 0)
        ci = np.where(sel, ci, 0)
        sel &= change[i][ci]
        r = np.hypot(X - cx, Yg - cy)
        tt = (rout[ang] - r) * sp[0]
        tg = target[i][ci]
        L = lab[:, :, z]; C = ct[:, :, z]
        to_w = sel & (L == 4) & (tt >= -1) & ((tg == 0) | (tt > tg + 0.3))
        to_b = sel & (tg > 0) & (tt >= 0) & (tt <= tg) & (L == 1)
        L[to_w] = np.where(C[to_w] < AIR, 0, 1)
        L[to_b] = 4
        n_w += int(to_w.sum()); n_b += int(to_b.sum())
    info.update(bark_to_wood=n_w, wood_to_bark=n_b)
    rep.append(info); print(info)
    # figure: depth before / after, cross-section at the region's middle
    zc = (z0 + z1) // 2
    fig, axs = plt.subplots(2, 2, figsize=(20, 12))
    ext = [Z[0], Z[-1], a1, a0]
    axs[0, 0].imshow(d.T, cmap="viridis", vmin=0, vmax=20, aspect="auto", extent=ext, interpolation="nearest")
    axs[0, 0].set_title(f"{case} {R['id']} bark depth before (rows angle, cols z)")
    axs[1, 0].imshow(np.where(newp, target, 0).T, cmap="viridis", vmin=0, vmax=20, aspect="auto", extent=ext, interpolation="nearest")
    axs[1, 0].set_title("after")
    for a in axs[:, 0]:
        a.axvline(z0, color="red"); a.axvline(z1, color="red")
    m = (lab0[:, :, zc] > 0) & (lab0[:, :, zc] < 7)
    xs, ys = np.nonzero(m)
    bx, by = slice(xs.min(), xs.max() + 1), slice(ys.min(), ys.max() + 1)
    show(axs[0, 1], ct[bx, by, zc], lab0[bx, by, zc], f"z{zc} before")
    show(axs[1, 1], ct[bx, by, zc], lab[bx, by, zc], f"z{zc} after")
    fig.tight_layout(); fig.savefig(out / f"{case}_{R['id']}.png", dpi=55); plt.close(fig)
ch = lab != lab0
x, y, z = np.nonzero(ch)
np.savez_compressed(out / f"{case}.npz", x=x.astype(np.int16), y=y.astype(np.int16), z=z.astype(np.int16), to=lab[ch], was=lab0[ch])
(out / f"{case}.json").write_text(json.dumps(rep, indent=1))
print(case, "voxels", int(ch.sum()), "cm3", round(int(ch.sum()) * float(np.prod(sp)) / 1000, 2))
