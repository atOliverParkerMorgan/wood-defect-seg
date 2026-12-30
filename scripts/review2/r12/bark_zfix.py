"""Round 12 (2026-12-17): bark blocks along the log ("frame-interval inconsistencies"), found and fixed per log.

The author saw the bark change abruptly between slices: its depth jumps over a block of slices (DUB_30 z1346-1384
10 -> 18 mm while the CT does not change), or the bark is missing (DUB_39, DUB_2, DUB_14) or present (DUB_25, DUB_24)
on a block of slices with straight ends. Such blocks come from per-frame drawings and pins.

Per angle (0.25 deg) and slice the bark's depth under the log outline d(z, a) and the CT profile 0-12 mm are read.
  depth blocks:    bark on both sides, |d - median of d over +-50 slices| > DEP_MM, as a block in (z, a) with straight
                   ends (most of its columns start and end on the same slices) of 4-120 slices and >= 2 deg
                   -> the depth is set to the median (bark below it -> wood, wood above it -> bark).
  presence blocks: bark present/absent unlike the majority over +-75 slices, same block test, then the block's CT
                   profile is compared with the profiles of bark and of bare columns at the same angles within
                   +-200 slices; flipped only when it is nearer the other class (nearest centroid, margin 0.8).
Writes OUT/CASE.npz (x, y, z, to, was) for a final-stage voxels edit, OUT/CASE.json (blocks) and OUT/CASE.png.

python bark_zfix.py CASE OUT_DIR       (cluster; LABELS env overrides the build's labels)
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

DEP_MM = 2.5
ZMIN, ZMAX = 4, 120
AMIN = 8                      # columns (2 deg)
EDGE = 0.5                    # share of columns starting (ending) within +-3 slices of the block's typical start (end)
NOPRES = {"DUB_4"}            # DUB_4: bark plates learned from the author's drawings, presence not touched
AIR = -800
NA = 1440


def blocks(cand, zext=(ZMIN, ZMAX)):
    lab, n = ndi.label(cand, structure=np.ones((3, 3)))
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == k
        zl = sl[0].stop - sl[0].start
        cols = np.nonzero(m.any(0))[0]
        if not (zext[0] <= zl <= zext[1]) or len(cols) < AMIN:
            continue
        st = np.array([np.argmax(m[:, j]) for j in cols])
        en = np.array([m.shape[0] - 1 - np.argmax(m[::-1, j]) for j in cols])
        es = max(np.mean(np.abs(st - np.median(st)) <= 3), np.mean(np.abs(en - np.median(en)) <= 3))
        if es < EDGE:
            continue
        out.append((k, sl, es))
    return lab, out


def main(case, out):
    root = Path("data/annotation/cases") / case
    meta = json.loads((root / "meta.json").read_text())
    sp = [float(v) for v in meta["zooms"]]
    lab = np.asarray(nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))).dataobj).astype(np.uint8)
    ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
    nx, ny, nz = lab.shape
    zs = [z for z in range(nz) if (lab[:, :, z] == 7).mean() < 0.2 and ((lab[:, :, z] > 0) & (lab[:, :, z] < 7)).sum() > 5000]
    z0, z1 = zs[0] + 10, zs[-1] - 10
    Z = np.arange(z0, z1 + 1)
    d = np.zeros((len(Z), NA), np.float32)
    prof = np.zeros((len(Z), NA, 6), np.float32)
    geo = {}
    for i, z in enumerate(Z):
        c, ll, g = unwrap(ct[:, :, z], lab[:, :, z], sp[0])
        geo[z] = g
        dep = np.arange(c.shape[0]) * 0.5 * sp[0]
        bk = ll == 4
        d[i] = np.where(bk.any(0), dep[bk.shape[0] - 1 - np.argmax(bk[::-1], 0)], 0)
        for k in range(6):
            s = (dep >= 2 * k) & (dep < 2 * k + 2)
            prof[i, :, k] = c[s].mean(0)
    pres = d > 0
    # depth blocks
    W = 50
    dn = np.where(pres, d, np.nan)
    pad = np.pad(dn, ((W, W), (0, 0)), constant_values=np.nan)
    med = np.full_like(d, np.nan)
    for i in range(0, len(Z), 2):                    # every 2nd slice, then filled in
        med[i] = np.nanmedian(pad[i: i + 2 * W + 1: 2], 0)
    med[1::2] = med[0:-1:2][: len(med[1::2])]
    cand_d = pres & ~np.isnan(med) & (np.abs(d - np.nan_to_num(med)) > DEP_MM)
    lab_d, bl_d = blocks(cand_d)
    fixd = np.zeros_like(pres)
    for k, sl, es in bl_d:
        fixd[sl] |= lab_d[sl] == k
    target = np.where(fixd, np.nan_to_num(med), d)
    # presence blocks
    info = {"case": case, "depth_blocks": [], "presence_blocks": []}
    for k, sl, es in bl_d:
        m = lab_d[sl] == k
        info["depth_blocks"].append(dict(z=[int(Z[sl[0].start]), int(Z[sl[0].stop - 1])],
                                         ang=[sl[1].start / 4, sl[1].stop / 4], edge=round(float(es), 2),
                                         mean_change_mm=round(float((d[sl] - np.nan_to_num(med[sl]))[m].mean()), 1)))
    fixp = np.zeros_like(pres)
    newp = pres.copy()
    if case not in NOPRES:
        Wp = 75
        cs = np.cumsum(np.pad(pres.astype(np.int32), ((1, 0), (0, 0))), 0)
        lo = np.clip(np.arange(len(Z)) - Wp, 0, len(Z)); hi = np.clip(np.arange(len(Z)) + Wp + 1, 0, len(Z))
        maj = (cs[hi] - cs[lo]) / (hi - lo)[:, None] > 0.5
        lab_p, bl_p = blocks(pres != maj, (ZMIN, 100))
        for k, sl, es in bl_p:
            m = lab_p[sl] == k
            own = bool(pres[sl][m].mean() > 0.5)
            cols = np.unique(np.nonzero(m)[1]) + sl[1].start
            za, zb = max(sl[0].start - 200, 0), min(sl[0].stop + 200, len(Z))
            ring = np.zeros(len(Z), bool); ring[za:zb] = True; ring[sl[0]] = False
            P = prof[ring][:, cols]; pr = pres[ring][:, cols]
            blk = prof[sl][m].mean(0)
            rec = dict(z=[int(Z[sl[0].start]), int(Z[sl[0].stop - 1])], ang=[sl[1].start / 4, sl[1].stop / 4],
                       edge=round(float(es), 2), labelled="bark" if own else "bare", flip=False)
            if pr.sum() > 50 and (~pr).sum() > 50:
                cb, cw = P[pr].mean(0), P[~pr].mean(0)
                sd = P.reshape(-1, 6).std(0) + 1
                db, dw = np.linalg.norm((blk - cb) / sd), np.linalg.norm((blk - cw) / sd)
                rec.update(d_bark=round(float(db), 2), d_bare=round(float(dw), 2))
                if (own and dw < 0.8 * db) or (not own and db < 0.8 * dw):
                    rec["flip"] = True
                    fixp[sl] |= m
                    newp[sl][m] = not own
                    if not own:   # depth for new bark: median bark depth at that angle nearby
                        dd = np.where(pr, d[ring][:, cols], np.nan)
                        mdep = np.nanmedian(dd, 0)
                        t = target[sl].copy()
                        for jj, j in enumerate(cols):
                            t[:, j - sl[1].start] = np.where(m[:, j - sl[1].start], mdep[jj], t[:, j - sl[1].start])
                        target[sl] = t
            info["presence_blocks"].append(rec)
    target = np.where(newp, target, 0)
    change = fixd | fixp
    # back to voxels
    xs, ys, zz, to, was = [], [], [], [], []
    X, Yg = np.mgrid[0:nx, 0:ny]
    for i in np.nonzero(change.any(1))[0]:
        z = int(Z[i]); cx, cy, rout, th = geo[z]
        cols = change[i]
        ang = (np.round(np.arctan2(Yg - cy, X - cx) / (2 * np.pi) * NA).astype(int)) % NA
        r = np.hypot(X - cx, Yg - cy)
        t = (rout[ang] - r) * sp[0]
        sel = cols[ang] & (t >= -1)
        L = lab[:, :, z]; C = ct[:, :, z]
        tg = target[i][ang]
        to_wood = sel & (L == 4) & ((tg == 0) | (t > tg + 0.3))
        to_bark = sel & (tg > 0) & (t >= 0) & (t <= tg) & (L == 1)
        for msk, v in ((to_wood, None), (to_bark, 4)):
            a, b = np.nonzero(msk)
            if not len(a):
                continue
            xs.append(a); ys.append(b); zz.append(np.full(len(a), z))
            was.append(L[a, b])
            to.append(np.where(C[a, b] < AIR, 0, 1).astype(np.uint8) if v is None else np.full(len(a), 4, np.uint8))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if xs:
        np.savez_compressed(out / f"{case}.npz", x=np.concatenate(xs).astype(np.int16), y=np.concatenate(ys).astype(np.int16),
                            z=np.concatenate(zz).astype(np.int16), to=np.concatenate(to), was=np.concatenate(was))
    vox = float(np.prod(sp)) / 1000
    nb = int(sum(len(v) for v in xs))
    info.update(voxels=nb, cm3=round(nb * vox, 2), to_bark=int(sum((v == 4).sum() for v in to)) if to else 0)
    (out / f"{case}.json").write_text(json.dumps(info, indent=1))
    fig, axs = plt.subplots(2, 1, figsize=(24, 12))
    ext = [Z[0], Z[-1], 360, 0]
    for a, v, tt in ((axs[0], d, "before"), (axs[1], target, "after")):
        a.imshow(v.T, cmap="viridis", vmin=0, vmax=20, aspect="auto", extent=ext, interpolation="nearest")
        a.set_title(f"{case} bark depth mm {tt} (rows angle, cols z)")
    for b in info["depth_blocks"] + [p for p in info["presence_blocks"] if p["flip"]]:
        axs[0].add_patch(plt.Rectangle((b["z"][0], b["ang"][0]), b["z"][1] - b["z"][0], b["ang"][1] - b["ang"][0],
                                       fill=False, ec="red", lw=0.8))
    fig.tight_layout(); fig.savefig(out / f"{case}.png", dpi=50); plt.close(fig)
    print(case, len(info["depth_blocks"]), "depth blocks", sum(p["flip"] for p in info["presence_blocks"]), "of",
          len(info["presence_blocks"]), "presence blocks flipped", nb, "voxels")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
