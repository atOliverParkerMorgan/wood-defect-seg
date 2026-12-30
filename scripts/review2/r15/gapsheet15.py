"""Round 15, laptop: the longest-lying gaps/blocks of gaps15.py in the radial plane along the log: CT, labels (after EDITS dir). python gapsheet15.py OUT.png KIND FIRST LAST [CASE]"""
import json, sys, glob
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spot15 import ct_, lab_, edited, WIN, D
from steps_view import pan
from scipy import ndimage as ndi
out, kind, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); only = sys.argv[5:] ; R = []
for f in glob.glob(str(D / "annotation/r15/gaps/*_gaps.json")):
    c = Path(f).name[:-10]
    if only and c not in only: continue
    R += [(c, *r) for r in json.load(open(f)) if r[0] == kind and (r[9] > .6 if kind == "gap" else r[9] < .4)]
R = sorted(R, key=lambda r: -r[2])[a:b]; nc = 6; nr = -(-len(R) // nc); fig, ax = plt.subplots(3 * nr, nc, figsize=(3 * nc, 6.2 * nr), squeeze=False); [q.axis("off") for q in ax.ravel()]
for n, (c, _, s, x, y, z, *g) in enumerate(R):
    x, y, z = int(x), int(y), int(z); ct, lab = ct_(c), lab_(c); w = "b" if np.isfinite(g[2]) and g[1] < -380 else "k"; h = 26; k = 45
    sl = lab[:, :, z]; cx, cy = (np.mean(v) for v in np.nonzero(sl)); th = np.arctan2(y - cy, x - cx); r0 = np.hypot(x - cx, y - cy); t = np.arange(r0 - 34, r0 + 30); z0, z1 = max(z - k, 0), min(z + k, lab.shape[2])
    B = (slice(max(x - 48, 0), min(x + 48, lab.shape[0])), slice(max(y - 48, 0), min(y + 48, lab.shape[1])), slice(z0, z1)); f = D / f"annotation/r15/final2/all/{c}.npz"; L = edited(c, B, lab, [f] if f.exists() else []); V = np.array(ct[B])
    X = np.clip((cx + t * np.cos(th)).round().astype(int) - B[0].start, 0, V.shape[0] - 1); Y = np.clip((cy + t * np.sin(th)).round().astype(int) - B[1].start, 0, V.shape[1] - 1); i, j = 3 * (n // nc), n % nc
    pan(ax[i, j], V[X, Y], None, WIN[w], "auto", f"#{a+n} {c} {x},{y},{z} t{g[4]:.2f}"); pan(ax[i + 1, j], V[X, Y], L[X, Y], WIN[w], "auto", f"radial z{z0}-{z1} {s}v"); pan(ax[i + 2, j], V[:, :, z - z0], L[:, :, z - z0], WIN[w], 1, f"section z{z}")
fig.tight_layout(); fig.savefig(out, dpi=60)
