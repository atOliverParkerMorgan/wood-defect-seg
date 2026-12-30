"""Round 15: the bark along the log without short holes and short blocks. LABELS=<state> python fill15.py CASE OUT -> <case>_fill.npz
Gap: Wood with Bark before and after it in the same column, at most N slices apart. A bare spot would be air at that radius, not tissue, so it is Bark; unless the CT says wood (t) or a knot swells the surface there.
Loose: tissue labelled Background between Bark in the same column is a flake of bark.
Block: Bark with Wood before and after it, only where bark and wood differ in the CT and the piece is as grey as the wood. Places near the author's points of the other class stay."""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
N, MIN, CON = 24, 300, 40; S6 = ndi.generate_binary_structure(3, 1)
def short(b, w):
    """voxels of w in a run between two b's at most N apart"""
    k = np.arange(b.shape[2], dtype=np.int32); last = np.maximum.accumulate(np.where(b, k, -9999), 2); nxt = np.minimum.accumulate(np.where(b, k, 99999)[:, :, ::-1], 2)[:, :, ::-1]; return w & (nxt - last <= N + 1)
def pieces(lab, ct, m, gap, stop):
    """the pieces of m that the CT allows"""
    q, n = ndi.label(ndi.binary_opening(m, np.ones((2, 2, 2), bool))); s = np.bincount(q.ravel()); out = np.zeros(m.shape, bool); used = [0, 0]
    for j, g in enumerate(ndi.find_objects(q), 1):
        if s[j] < MIN: continue
        w = tuple(slice(max(a.start - 10, 0), a.stop + 10) for a in g); p = q[w] == j; L, C = lab[w], ct[w]; near = ndi.binary_dilation(p, S6, iterations=6) & ~p; deep = ~ndi.binary_dilation(L == 0, np.ones((3, 3, 1), bool), iterations=2)
        med = lambda a: float(np.median(C[a])) if a.sum() > 40 else np.nan
        v, b, t = med(p & deep), med(near & deep & (L == 4)), med(near & deep & (L == 1)); d = b - t; r = (v - t) / d if abs(d) >= CON else np.nan
        ok = (r > .5 if np.isfinite(r) else not (near & (L == 2)).any()) if gap else (np.isfinite(r) and r < .35)
        if ok: out[w] |= p & ~stop[w]; used[0] += 1; used[1] += int(s[j])
    return out, used
def near_points(P, cls, shape):
    m = np.zeros(shape, bool)
    for x, y, z, k in P:
        if k in cls: m[max(x - 4, 0):x + 5, max(y - 4, 0):y + 5, max(z - 6, 0):z + 7] = True
    return m
def loose(lab, ct, stop):
    """tissue labelled Background with Bark before and after it in the same column: flakes of bark that stand off the log"""
    c = ndi.gaussian_filter(np.where(lab == 7, -1000, ct).astype(np.float32), (.6, .6, 1)); m = short(lab == 4, (lab == 0) & (c > -600)); q, n = ndi.label(ndi.binary_opening(m, np.ones((2, 2, 2), bool))); s = np.bincount(q.ravel()); s[0] = 0; k = s >= MIN; return k[q] & ~stop, [int(k.sum()), int(s[k].sum())]
def fill(lab, ct, P):
    a = lab.copy(); l, _ = loose(a, ct, near_points(P, (0, 1, 2, 3, 5, 6), a.shape)); a[l] = 4; g, n = pieces(a, ct, short(a == 4, a == 1), True, near_points(P, (1, 2, 3, 5, 6), a.shape)); a[g] = 4
    b, k = pieces(a, ct, short(a == 1, a == 4), False, near_points(P, (4,), a.shape)); a[b] = 1; q, m = ndi.label(a == 4); c = np.bincount(q.ravel()); c[0] = 9999; t = ndi.binary_dilation(b, S6); u = np.unique(q[t]); u = u[c[u] < 200]; r = np.isin(q, u) & ~near_points(P, (4,), a.shape); a[r] = 1; return a, n, k   # crumbs the cut left behind
if __name__ == "__main__":
    import nibabel as nib
    c, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); im = nib.load(os.environ["LABELS"]); lab = np.asarray(im.dataobj).astype(np.uint8); ct = np.asarray(nib.load(json.loads((Path("data/annotation/cases") / c / "meta.json").read_text())["ct"]).dataobj).astype(np.int16)
    i = np.nonzero((lab == 4).any(2)); B = tuple(slice(v.min(), v.max() + 1) for v in i); f = Path.home() / f"r13/pins/{c}.npz"; P = np.load(f)["p"].astype(int) if f.exists() else np.zeros((0, 4), int); P = P[((P[:, 0] >= B[0].start) & (P[:, 1] >= B[1].start) & (P[:, 0] < B[0].stop) & (P[:, 1] < B[1].stop))] - [B[0].start, B[1].start, 0, 0]
    old = lab[B]; new, g, b = fill(old, ct[B], P); x, y, z = np.nonzero(new != old); np.savez_compressed(out / f"{c}_fill.npz", x=(x + B[0].start).astype(np.uint16), y=(y + B[1].start).astype(np.uint16), z=z.astype(np.uint16), to=new[x, y, z], was=old[x, y, z])
    mm = float(np.prod(im.header.get_zooms()[:3])) / 1000; print("OK", c, f"gaps {g[0]} -> Bark {((new == 4) & (old == 1)).sum() * mm:.1f} cm3, loose {((new == 4) & (old == 0)).sum() * mm:.1f} cm3, blocks {b[0]} -> Wood {((new == 1) & (old == 4)).sum() * mm:.1f} cm3", flush=True)
