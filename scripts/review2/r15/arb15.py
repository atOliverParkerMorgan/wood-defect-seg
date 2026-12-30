"""Round 15: Bark or Wood, where the present state and release 2026-12-02 disagree. Rounds 12-14 cut some flat ends by taking the author's bark away (or laid bark on
bare wood, DUB_23 z90-330). Each voxel of the disagreement asks the CT: t = 0 at the grey of the wood beside it, 1 at the grey of the bark beside it (both only where the
two states agree, same angle and place along the log), averaged over its neighbourhood; the author's points count as sure voxels. The old class returns only on clear evidence.
LABELS=<state> python arb15.py CASE OUT"""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
DZ, DA = 16, 8.   # cells for the reference greys: slices, degrees
def dist(m, sp): return np.stack([ndi.distance_transform_edt(~m[:, :, k], sampling=sp[:2]) if m[:, :, k].any() else np.full(m.shape[:2], 99.) for k in range(m.shape[2])], 2).astype(np.float32)
def refs(c, m, key, n):
    """median of c on m in every cell, holes and noise filled from the cells around."""
    q = ndi.median(c[m], key[m], np.arange(n)) if m.any() else np.full(n, np.nan); k = np.bincount(key[m], minlength=n); return np.where(k >= 25, q, np.nan)
def fill(g):
    """g: angle x z, angle is round"""
    o = np.empty_like(g); p = np.pad(g, ((3, 3), (0, 0)), mode="wrap"); p = np.pad(p, ((0, 0), (3, 3)), constant_values=np.nan)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                a = np.nanmedian(p[i + 2:i + 5, j + 2:j + 5]); o[i, j] = a if np.isfinite(a) else np.nanmedian(p[i:i + 7, j:j + 7])
    return o
def judge(ct, a, b, sp, pins, up=.58, down=.38):
    """a = old, b = present (one block). -> new labels, t field"""
    D = ((a == 4) & (b == 1)) | ((a == 1) & (b == 4)); new = b.copy()
    if not D.any(): return new, None
    c = ndi.gaussian_filter(np.clip(ct, -1000, 600).astype(np.float32), (.8, .8, 1.5)); da = dist((a == 0) | (b == 0), sp); dD = dist(D, sp)
    s = np.isin(b, (1, 2, 3, 4)).any(2); X, Y = np.nonzero(s); cx, cy = X.mean(), Y.mean(); x, y = np.mgrid[:b.shape[0], :b.shape[1]]; ang = (np.degrees(np.arctan2(y - cy, x - cx)) % 360 // DA).astype(int); na = int(360 // DA); nz = -(-b.shape[2] // DZ)
    key = (ang[:, :, None] * nz + (np.arange(b.shape[2]) // DZ)[None, None]).astype(np.int32); same = a == b
    W = refs(c, same & (b == 1) & (dD > .8) & (dD < 5) & (da > .8), key, na * nz).reshape(na, nz); K = refs(c, same & (b == 4) & (dD < 6) & (da > .8), key, na * nz).reshape(na, nz)
    W, K = fill(W), fill(K); g = np.nanmedian(K - W) if np.isfinite(K - W).any() else 0; d = K - W; ok = np.isfinite(d) & (abs(d) > 40) & (np.sign(d) == np.sign(g))
    w = np.where(ok, np.clip((abs(np.nan_to_num(d)) - 40) / 60, 0, 1), 0); i = np.nonzero(D); k = key[i]; t = np.clip((c[i] - np.nan_to_num(W).ravel()[k]) / np.where(ok, d, 1).ravel()[k], -.5, 1.5); wt = w.ravel()[k] * (.25 + .75 * (da[i] > .8))
    T, V = np.zeros(b.shape, np.float32), np.zeros(b.shape, np.float32); T[i] = t * wt; V[i] = wt
    for cls, val in ((4, 1.2), (1, -.2)):
        p = pins[pins[:, 3] == cls]; m = np.zeros(b.shape, bool); m[p[:, 0], p[:, 1], p[:, 2]] = True; m = ndi.binary_dilation(m, np.ones((3, 3, 3), bool)) & D; T[m] = val * 12; V[m] = 12
    G = lambda v: ndi.gaussian_filter(v, (2.5, 2.5, 6), truncate=3); S, N = G(T), G(V); t = np.where(N > .02, S / np.maximum(N, 1e-6), .5)
    new[D & (a == 4) & (t > up)] = 4; new[D & (a == 1) & (t < down)] = 1; return new, t
if __name__ == "__main__":
    import nibabel as nib
    case, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sp = [float(v) for v in meta["zooms"]]; vox = np.prod(sp[:3]) / 1000
    rd = lambda f: np.asarray(nib.load(str(f)).dataobj); b = rd(os.environ["LABELS"]).astype(np.uint8); a = rd(Path("data/release/final_labels_2026-12-02/logs") / f"{case}.nii.gz").astype(np.uint8); ct = nib.load(meta["ct"]); ct = np.asarray(ct.dataobj).astype(np.int16)
    f = Path.home() / f"r13/pins/{case}.npz"; P = np.load(f)["p"].astype(int) if f.exists() else np.zeros((0, 4), int); R = []
    for z in range(0, b.shape[2], 192):
        lo, hi = max(z - 32, 0), min(z + 224, b.shape[2]); p = P[(P[:, 2] >= lo) & (P[:, 2] < hi)] - [0, 0, lo, 0]; s = slice(lo, hi); n, _ = judge(ct[:, :, s], a[:, :, s], b[:, :, s], sp, p); m = n != b[:, :, s]; m[:, :, :z - lo] = False; m[:, :, z - lo + 192:] = False; i = np.nonzero(m); R.append((i[0], i[1], i[2] + lo, n[i], b[:, :, s][i]))
    x, y, z, to, was = (np.concatenate(v) for v in zip(*R)); np.savez_compressed(out / f"{case}_arb.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=to, was=was)
    print("OK", case, "disagree cm3: old bark %.1f old wood %.1f" % (((a == 4) & (b == 1)).sum() * vox, ((a == 1) & (b == 4)).sum() * vox), "returned: bark %.1f wood %.1f" % ((to == 4).sum() * vox, (to == 1).sum() * vox), flush=True)
