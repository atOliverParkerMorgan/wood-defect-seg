"""The largest changed pieces of one fix step: python pick13.py FIXDIR STEP N [per-log cap] -> CASE:z:x:y[:k] items for fixview.py."""
import glob, os, sys
import numpy as np
from scipy import ndimage as ndi
D, st, N, cap = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 3
r = []
for f in glob.glob(f"{D}/{st}/*.npz"):
    e = np.load(f); q = np.stack([e[k].astype(int) for k in "xyz"], 1); o = q.min(0); h = (q - o) // 2
    v = np.zeros(h.max(0) + 1, bool); v[tuple(h.T)] = True
    c, n = ndi.label(v, np.ones((3, 3, 3))); lb = c[tuple(h.T)]; s = np.bincount(lb)
    for i in np.argsort(-s)[:cap]:
        if not s[i]:
            continue
        m = q[lb == i]; zc = int(np.median(m[:, 2])); m = m[np.abs(m[:, 2] - zc) <= 2]
        if len(m):
            p = m[np.argmin(((m - np.median(m, 0)) ** 2).sum(1))]; r.append((int(s[i]), os.path.basename(f)[:-4], zc, int(p[0]), int(p[1])))
r.sort(reverse=True)
print(" ".join(f"{c}:{z}:{x}:{y}" + (":k" if st == "knot" else "") for _, c, z, x, y in r[:N]))
print([a[:2] for a in r[:N]], file=sys.stderr)
