"""Round 15: places where Bark is missing for at most N slices, or lies in Wood for at most N slices, column by column, joined to pieces. LABELS=<state> python gaps15.py CASE OUT -> <case>_gaps.json
row: kind, voxels, x y z, slices, greys of the piece / the bark beside it / the wood beside it, t (0 wood, 1 bark), author's points inside"""
import json, os, sys
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
N = 24; c, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); meta = json.loads((Path("data/annotation/cases") / c / "meta.json").read_text()); ct = np.asarray(nib.load(meta["ct"]).dataobj).astype(np.int16)
i = np.nonzero((lab == 4).any(2)); B = tuple(slice(v.min(), v.max() + 1) for v in i); lab, ct = lab[B], ct[B]; f = Path.home() / f"r13/pins/{c}.npz"; P = np.load(f)["p"].astype(int) if f.exists() else np.zeros((0, 4), int)
def short(b, w):
    """voxels of w in a run between two b's at most N apart"""
    L = b.shape[2]; k = np.arange(L, dtype=np.int32); last = np.maximum.accumulate(np.where(b, k, -9999), 2); nxt = np.minimum.accumulate(np.where(b, k, 99999)[:, :, ::-1], 2)[:, :, ::-1]; return w & (nxt - last <= N + 1)
R = []; bark, wood = lab == 4, lab == 1
for kind, m in (("gap", short(bark, wood)), ("block", short(wood, bark))):
    m = ndi.binary_opening(m, np.ones((2, 2, 2), bool)); q, n = ndi.label(m); s = np.bincount(q.ravel()); s[0] = 0; o = ndi.find_objects(q)
    for j in np.argsort(-s)[:40]:
        if s[j] < 700: break
        g = o[j - 1]; w = tuple(slice(max(a.start - 10, 0), a.stop + 10) for a in g); p = q[w] == j; near = ndi.binary_dilation(p, ndi.generate_binary_structure(3, 1), iterations=6); far = ~ndi.binary_dilation(lab[w] == 0, np.ones((3, 3, 1), bool), iterations=2)
        med = lambda a: float(np.median(ct[w][a])) if a.sum() > 40 else float("nan"); e = near & ~p & far; v = med(p & far), med(e & (lab[w] == 4)), med(e & (lab[w] == 1)); at = [int(np.median(a)) + t.start + b.start for a, t, b in zip(np.nonzero(p), w, (B[0], B[1], slice(0, 1)))]
        lo = [t.start + b.start for t, b in zip(g, (B[0], B[1], slice(0, 1)))]; hi = [t.stop + b.start for t, b in zip(g, (B[0], B[1], slice(0, 1)))]; pin = int((((P[:, :3] >= lo) & (P[:, :3] < hi)).all(1)).sum()); R.append([kind, int(s[j]), *at, g[2].stop - g[2].start, *v, (v[0] - v[2]) / (v[1] - v[2]) if abs(v[1] - v[2]) > 1 else float("nan"), pin])
(out / f"{c}_gaps.json").write_text(json.dumps(R, default=float)); print("OK", c, len(R), sum(r[1] for r in R), flush=True)
