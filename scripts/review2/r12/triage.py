"""Round 12 triage: measure on one log's labels the four errors found on DUB_35/36 (2026-12-17), so the other logs can be
ranked and the worst looked at first. Thresholds per log from its own wood grey (CT calibration differs by log).

A galleries: shell (outline to DEPTH_MM, not Bark) voxels labelled Healthy wood, cores darker than air + CORE_F*(wood-air)
  in pieces >= MIN_VOX, rim < air + RIM_F*(wood-air); pieces touching outside air or a crack over 30 % left out
B crack in decay: Crack inside the per-slice convex hull of each rot piece (>= 30 voxels) grown 4 mm
C rot: (grow) tissue darker than the wood's 5th percentile (CT smoothed 1 voxel), Healthy wood/Knot, within 6 mm of rot and
  connected to it; (sound) Rot brighter than the wood's median in 2x2 patches
D bark on the band (dark-band logs only): 1-degree columns whose bark median is below the midpoint of the bark plates'
  and the band's grey, in blocks >= 3 deg x 10 slices

python triage.py CASE OUT_DIR    (cluster, labels = cases/CASE/final/CASE.nii.gz unless LABELS is set)
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

DEPTH_MM, CORE_F, RIM_F, MIN_VOX = 35.0, 0.31, 0.56, 8
BAND_LOGS = {"DUB_14", "DUB_16", "DUB_17", "DUB_18", "DUB_22", "DUB_23", "DUB_36", "DUB_40"}


def log_mask(c2):
    return ndi.binary_fill_holes(ndi.binary_closing(c2 > -628, iterations=3))


def main(case, out_dir):
    root = Path("data/annotation/cases") / case
    meta = json.loads((root / "meta.json").read_text())
    lab = np.asarray(nib.load(os.environ.get("LABELS", str(root / "final" / f"{case}.nii.gz"))).dataobj).astype(np.uint8)
    ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
    sp = [float(v) for v in meta["zooms"]]
    vc = float(np.prod(sp)) / 1e3
    w = ct[lab == 1][::50].astype(np.float32)
    wood_med, wood_p5 = float(np.median(w)), float(np.percentile(w, 5))
    air = -1000.0
    core_t, rim_t = air + CORE_F * (wood_med - air), air + RIM_F * (wood_med - air)
    res = {"case": case, "wood_median": wood_med, "wood_p5": wood_p5, "core_t": core_t, "rim_t": rim_t,
           "volumes": {n: round(float((lab == k).sum()) * vc, 2) for k, n in
                       enumerate(["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ignore"])}}
    st = np.ones((3, 3, 3), bool)
    nz = lab.shape[2]
    # A
    gal_v, gal_n, gal_z = 0, 0, []
    for a in range(0, nz, 96):
        b = min(a + 96, nz)
        lo, hi = max(a - 8, 0), min(b + 8, nz)
        c = ct[:, :, lo:hi].astype(np.float32)
        L = lab[:, :, lo:hi]
        zone = np.zeros(L.shape, bool)
        for k in range(L.shape[2]):
            if ((L[:, :, k] > 0) & (L[:, :, k] < 7)).any():
                zone[:, :, k] = (ndi.distance_transform_edt(log_mask(c[:, :, k])) * sp[0] < DEPTH_MM)
        core = zone & (L == 1) & (c < core_t)
        cl, n = ndi.label(core, st)
        if n:
            keep = np.bincount(cl.ravel(), minlength=n + 1) >= MIN_VOX
            keep[0] = False
            core = keep[cl]
        g = core | (ndi.binary_dilation(core, st) & (L == 1) & (c < rim_t))
        pl, n = ndi.label(g, st)
        if n:
            bg = ndi.binary_dilation(L == 0)
            cr = ndi.binary_dilation(L == 5)
            tot = np.bincount(pl.ravel(), minlength=n + 1)
            fb = np.bincount(pl.ravel(), weights=bg.ravel(), minlength=n + 1) / np.maximum(tot, 1)
            fc = np.bincount(pl.ravel(), weights=cr.ravel(), minlength=n + 1) / np.maximum(tot, 1)
            ok = (fb <= 0.3) & (fc <= 0.3)
            ok[0] = False
            g = ok[pl]
            sel = g[:, :, a - lo:a - lo + (b - a)]
            gal_v += int(sel.sum())
            gal_n += int(len(np.unique(pl[:, :, a - lo:a - lo + (b - a)][sel])))
            gal_z += [a + int(k) for k in np.nonzero(sel.any((0, 1)))[0][::10]]
    res["A_galleries_cm3"] = round(gal_v * vc, 2)
    res["A_pieces"] = gal_n
    # B and C
    from skimage.morphology import convex_hull_image
    dil = int(round(4.0 / sp[0]))
    yy, xx = np.ogrid[-dil:dil + 1, -dil:dil + 1]
    disk = xx * xx + yy * yy <= dil * dil
    b_vox, b_z = 0, {}
    for z in range(nz):
        r = lab[:, :, z] == 3
        if r.sum() < 30:
            continue
        cl, n = ndi.label(r, np.ones((3, 3), bool))
        size = np.bincount(cl.ravel())
        for i in np.nonzero(size[1:] >= 30)[0] + 1:
            xs, ys = np.nonzero(cl == i)
            bx = slice(max(xs.min() - dil - 2, 0), xs.max() + dil + 3)
            by = slice(max(ys.min() - dil - 2, 0), ys.max() + dil + 3)
            h = convex_hull_image(ndi.binary_dilation(cl[bx, by] == i, disk))
            cnt = int((h & (lab[bx, by, z] == 5)).sum())
            b_vox += cnt
            if cnt:
                b_z[z // 50 * 50] = b_z.get(z // 50 * 50, 0) + cnt
    res["B_crack_in_rot_cm3"] = round(b_vox * vc, 2)
    res["B_worst_z"] = sorted(b_z.items(), key=lambda kv: -kv[1])[:5]
    rot = lab == 3
    if rot.any():
        sm = ndi.gaussian_filter(ct.astype(np.float32), 1.0)
        near = ndi.distance_transform_edt(~rot, sampling=sp) <= 6.0
        cand = near & np.isin(lab, (1, 2)) & (sm < wood_p5)
        cl, n = ndi.label(cand | rot, st)
        ok = np.zeros(n + 1, bool)
        ok[np.unique(cl[rot])] = True
        ok[0] = False
        grow = ok[cl] & cand
        res["C_rot_grow_cm3"] = round(float(grow.sum()) * vc, 2)
        gz = np.nonzero(grow.any((0, 1)))[0]
        res["C_grow_z"] = [int(gz.min()), int(gz.max())] if gz.size else None
        snd = ndi.binary_opening(rot & (sm > wood_med), np.ones((2, 2, 1), bool))
        res["C_rot_sound_cm3"] = round(float(snd.sum()) * vc, 2)
        del sm, near, cand, cl
    else:
        res["C_rot_grow_cm3"] = res["C_rot_sound_cm3"] = 0.0
    # D
    if case in BAND_LOGS:
        sys.path.insert(0, str(Path(__file__).parent))
        from polar import unwrap
        meds, thk = [], []
        zs = list(range(0, nz, 2))
        for z in zs:
            l2 = lab[:, :, z]
            m = np.full(360, np.nan)
            if (l2 == 4).any():
                c, l, _ = unwrap(ct[:, :, z], l2, sp[0])
                bk = l == 4
                for a_ in range(360):
                    cb = c[:, a_ * 4:a_ * 4 + 4][bk[:, a_ * 4:a_ * 4 + 4]]
                    if cb.size > 8:
                        m[a_] = np.median(cb)
            meds.append(m)
        med = np.array(meds)
        bark_med = float(np.nanmedian(med))
        bandv = []
        for z in range(0, nz, 40):
            l2 = lab[:, :, z]
            if (l2 == 4).any():
                dw = ndi.distance_transform_edt(l2 != 4) * sp[0]
                bandv.append(ct[:, :, z][(l2 == 1) & (dw > 1.5) & (dw < 6)])
        band = float(np.median(np.concatenate(bandv))) if bandv else bark_med
        thr = (bark_med + band) / 2
        fl = np.nan_to_num(med, nan=0) < thr
        fl &= np.isfinite(med)
        W = np.concatenate([fl[:, -20:], fl, fl[:, :20]], 1)
        op = ndi.binary_closing(ndi.binary_opening(W, np.ones((5, 3))), np.ones((3, 3)))[:, 20:-20]
        cl, n = ndi.label(op)
        sz = np.bincount(cl.ravel())
        keep = sz >= 60
        keep[0] = False
        blocks = []
        for i in np.nonzero(keep)[0]:
            zz, aa = np.nonzero(cl == i)
            blocks.append([zs[zz.min()], zs[zz.max()], int(aa.min()), int(aa.max()), int(len(zz))])
        res["D_bark_med"], res["D_band_med"], res["D_thr"] = bark_med, band, thr
        res["D_blocks"] = blocks
        res["D_block_cells"] = int(sum(b[4] for b in blocks))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"{case}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (list, dict))}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
