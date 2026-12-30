"""Round 15: Bark that has the grey of the bright stripe (sapwood) beneath it on DUB_2/29/35/39, where the stripe is Wood by the release convention (author, 2026-10-28).
Only these four logs. On the fresh logs (6, 10, 26) it cut into the inner bark, on the dried ones into porous bark (DUB_16 z999); on 19 23 24 27 28 30 31 34 the inner bark is Bark by convention.
LABELS=<state> python stripe15.py CASE OUT.  t = 0 at the bark's grey, 1 at the wood's just beneath it, both measured on this log in blocks; smoothed; solid pieces only; the author's Bark points win."""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
LOGS = ("DUB_2", "DUB_29", "DUB_35", "DUB_39"); P1 = np.ones((3, 3, 1), bool); S6 = ndi.generate_binary_structure(3, 1); C4 = S6[:, :, 1:2]
def pieces(ct, lab, pins, cut=.62, least=1500):
    """One crop. -> mask Bark -> Wood, greys (wood, bark)"""
    bark = lab == 4; none = np.zeros(lab.shape, bool)
    if bark.sum() < 5000 or (lab == 1).sum() < 5000: return none, None
    v = np.clip(ct, -1000, 500).astype(np.float32); tis = lab > 0; w = tis.astype(np.float32); sg = (1.1, 1.1, 3); c = ndi.gaussian_filter(v * w, sg) / np.maximum(ndi.gaussian_filter(w, sg), .05)   # air does not darken the rim
    deep = ndi.binary_erosion(tis, P1); nb = ndi.binary_dilation(bark, P1, iterations=4) & (lab == 1) & ~ndi.binary_dilation(bark, P1); s = float(np.median(c[nb & deep])); q = c[bark & deep]; b = float(np.percentile(q, 30 if np.median(q) < s else 70))   # the third farther from wood: part of the bark may be false
    if abs(s - b) < 110: return none, (s, b)
    stone = ndi.binary_dilation((v > max(s, b) + 330) & (c > max(s, b) + 60), S6, iterations=5)    # stones and mud in the bark are brighter than any wood
    t = (c - b) / (s - b); m = bark & (t > cut) & deep & ~stone; core = ndi.binary_opening(m, S6, iterations=2); m = ndi.binary_dilation(core, S6, iterations=3) & bark & (t > cut - .12) & ~stone
    p = pins[pins[:, 3] == 4]; g = none.copy(); g[p[:, 0], p[:, 1], p[:, 2]] = True; g = ndi.binary_dilation(g, np.ones((7, 7, 13), bool)) if len(p) else g; m &= ~g
    q, _ = ndi.label(m, np.ones((3, 3, 3))); k = np.bincount(q.ravel()); k[0] = 0; m = (k >= least)[q]
    if not m.any(): return m, (s, b)
    rest = bark & ~m; near = ndi.binary_dilation(m, np.ones((5, 5, 5), bool)); thin = rest & ~ndi.binary_dilation(ndi.binary_erosion(rest, P1), P1) & near & (t > .3) & ~g & ~stone; m |= thin; rest &= ~thin   # the rim left on bare wood
    q, _ = ndi.label(rest, S6); k = np.bincount(q.ravel()); k[0] = 0; bit = (k < 1500)[q] & rest & near & ~g & ~stone; ok = ndi.maximum(ndi.binary_dilation(lab == 0, S6), q, np.arange(len(k))) > 0; m |= bit & ~ok[q]   # crumbs inside the wood
    return m, (s, b)
if __name__ == "__main__":
    import nibabel as nib
    c, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    if c not in LOGS: sys.exit()
    lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); ct = np.asarray(nib.load(json.loads((Path("data/annotation/cases") / c / "meta.json").read_text())["ct"]).dataobj).astype(np.int16)
    f = Path.home() / f"r13/pins/{c}.npz"; P = np.load(f)["p"].astype(int) if f.exists() else np.zeros((0, 4), int); i = np.nonzero(np.isin(lab, (1, 4)).any(2)); B = tuple(slice(max(v.min() - 3, 0), v.max() + 4) for v in i); X, Y, Z = [], [], []; G = []
    for a in range(0, lab.shape[2], 150):
        lo, hi = max(a - 25, 0), min(a + 175, lab.shape[2]); p = P[(P[:, 2] >= lo) & (P[:, 2] < hi)] - [B[0].start, B[1].start, lo, 0]; p = p[((p[:, :2] >= 0) & (p[:, :2] < [s.stop - s.start for s in B])).all(1)]
        m, g = pieces(ct[B][:, :, lo:hi], lab[B][:, :, lo:hi], p); x, y, z = np.nonzero(m); z += lo; k = (z >= a) & (z < a + 150); X.append(x[k] + B[0].start); Y.append(y[k] + B[1].start); Z.append(z[k]); G.append(g and tuple(round(v) for v in g))
    x, y, z = map(np.concatenate, (X, Y, Z)); np.savez_compressed(out / f"{c}_stripe.npz", x=x.astype(np.uint16), y=y.astype(np.uint16), z=z.astype(np.uint16), to=np.full(len(x), 1, np.uint8), was=np.full(len(x), 4, np.uint8)); print("OK", c, len(x), "wood/bark", G, flush=True)
