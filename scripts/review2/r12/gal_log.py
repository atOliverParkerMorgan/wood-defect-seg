"""Galleries -> Insect on any log, the DUB_36 rule (build36.step_insect without the seam step), thresholds from the log's
own wood grey (npy/CASE_meta.json core_t, rim_t). python gal_log.py CASE [labels.npy] -> npy/CASE_r12.npy (labels after)
plus prints the change counts."""
import sys, json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
R = Path(__file__).resolve().parents[1]
DEPTH_MM, MIN_VOX, CHUNK = 35.0, 8, 96


def shell_zone(ct2, sp):
    log = ndi.binary_fill_holes(ndi.binary_closing(ct2 > -628, iterations=3))
    d = ndi.distance_transform_edt(log) * sp
    return (d > 0.5) & (d < DEPTH_MM)


def galleries(lab, ct, sp, CORE, RIM):
    nz = lab.shape[2]
    st = np.ones((3, 3, 3), bool)
    gal = np.zeros(lab.shape, bool)
    for a in range(0, nz, CHUNK):
        b = min(a + CHUNK, nz)
        lo, hi = max(a - 8, 0), min(b + 8, nz)
        c = np.asarray(ct[:, :, lo:hi]).astype(np.float32)
        L = np.asarray(lab[:, :, lo:hi])
        if not ((L > 0) & (L < 7)).any():
            continue
        zone = np.zeros(L.shape, bool)
        for k in range(L.shape[2]):
            if ((L[:, :, k] > 0) & (L[:, :, k] < 7)).any():
                zone[:, :, k] = shell_zone(c[:, :, k], sp)
        core = zone & (L == 1) & (c < CORE)
        cl, n = ndi.label(core, st)
        if n:
            keep = np.bincount(cl.ravel(), minlength=n + 1) >= MIN_VOX
            keep[0] = False
            core = keep[cl]
        rim = ndi.binary_dilation(core, st) & ~core & (L == 1) & (c < RIM)
        g = core | rim
        pl, n = ndi.label(g, st)
        if n:
            bg = ndi.binary_dilation(L == 0, ndi.generate_binary_structure(3, 1))
            cr = ndi.binary_dilation(L == 5, ndi.generate_binary_structure(3, 1))
            tot = np.bincount(pl.ravel(), minlength=n + 1)
            fb = np.bincount(pl.ravel(), weights=bg.ravel(), minlength=n + 1) / np.maximum(tot, 1)
            fc = np.bincount(pl.ravel(), weights=cr.ravel(), minlength=n + 1) / np.maximum(tot, 1)
            ok = (fb <= 0.3) & (fc <= 0.3)
            ok[0] = False
            g = ok[pl]
        gal[:, :, a:b] = g[:, :, a - lo:a - lo + (b - a)]
        print(a, int(gal[:, :, a:b].sum()), flush=True)
    return gal


if __name__ == "__main__":
    case = sys.argv[1]
    mt = json.load(open(R / "npy" / f"{case}_meta.json"))
    ct = np.load(R / "npy" / f"{case}_ct.npy", mmap_mode="r")
    lab = np.load(sys.argv[2] if len(sys.argv) > 2 else R / "npy" / f"{case}_lab.npy")
    gal = galleries(lab, ct, mt["sp"][0], mt["core_t"], mt["rim_t"])
    out = lab.copy()
    out[gal] = 6
    np.save(R / "npy" / f"{case}_r12.npy", out)
    np.save(R / "npy" / f"{case}_galadd.npy", gal)
    vc = float(np.prod(mt["sp"])) / 1e3
    print("added insect", int(gal.sum()), round(gal.sum() * vc, 1), "cm3", "core_t", mt["core_t"], "rim_t", mt["rim_t"])
