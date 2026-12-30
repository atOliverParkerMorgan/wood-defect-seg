"""Round 15, laptop: random places of an edit (chance by volume) in the radial plane along the log and in section: CT, before, after. python fillsheet15.py OUT.png DIR SUFFIX SEED N TO [CASE ...]"""
import os, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spot15 import ct_, lab_, edited, pins_, WIN, D
from steps_view import pan, RGB
out, d, suf, seed, N, to = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); only = sys.argv[7:]; rng = np.random.default_rng(seed)
F = [f for f in sorted(d.glob(f"*{suf}.npz")) if not only or f.name[:-len(suf + ".npz")] in only]; E = []
for f in F:
    e = np.load(f); m = (e["to"] == to) & (e["was"] == int(os.environ["WAS"]) if "WAS" in os.environ else True); E.append((f, np.c_[e["x"][m], e["y"][m], e["z"][m]].astype(int)))
w = np.array([len(e) for _, e in E], float); nc = 7; nr = -(-N // nc); fig, ax = plt.subplots(5 * nr, nc, figsize=(2.6 * nc, 9.0 * nr), squeeze=False); [q.axis("off") for q in ax.ravel()]
for n in range(N):
    f, e = E[rng.choice(len(E), p=w / w.sum())]; c = f.name[:-len(suf + ".npz")]; x, y, z = e[rng.integers(len(e))]; ct, lab = ct_(c), lab_(c); g = D / f"annotation/r15/final2/all/{c}.npz"; sl = np.array(lab[:, :, z]); cx, cy = (np.mean(v) for v in np.nonzero(sl)); th = np.arctan2(y - cy, x - cx); r0 = np.hypot(x - cx, y - cy); t = np.arange(r0 - 28, r0 + 24); h = 36; z0, z1 = max(z - 40, 0), min(z + 40, lab.shape[2])
    B = (slice(max(x - h, 0), min(x + h, lab.shape[0])), slice(max(y - h, 0), min(y + h, lab.shape[1])), slice(z0, z1)); V = np.array(ct[B]); L0 = edited(c, B, lab, [g]); L1 = edited(c, B, lab, [g, f]); k = "b" if np.median(V[L0 == 1]) < -380 else "k"
    X = np.clip((cx + t * np.cos(th)).round().astype(int) - B[0].start, 0, V.shape[0] - 1); Y = np.clip((cy + t * np.sin(th)).round().astype(int) - B[1].start, 0, V.shape[1] - 1); i, j = 5 * (n // nc), n % nc
    pan(ax[i, j], V[X, Y], None, WIN[k], "auto", f"#{n} {c} {x},{y},{z}"); pan(ax[i + 1, j], V[X, Y], L0[X, Y], WIN[k], "auto", "before"); pan(ax[i + 2, j], V[X, Y], L1[X, Y], WIN[k], "auto", "after")
    pan(ax[i + 3, j], V[:, :, z - z0], L0[:, :, z - z0], WIN[k], 1, f"section before"); pan(ax[i + 4, j], V[:, :, z - z0], L1[:, :, z - z0], WIN[k], 1, "after"); p = pins_(c); p = p[(abs(p[:, 2] - z) <= 1) & (abs(p[:, 0] - x) < h) & (abs(p[:, 1] - y) < h)]
    for q in (3, 4): ax[i + q, j].scatter(p[:, 1] - B[1].start, p[:, 0] - B[0].start, s=8, c=[RGB.get(int(v), (1, 1, 0)) for v in p[:, 3]], edgecolors="w", linewidths=.4)
fig.tight_layout(); fig.savefig(out, dpi=62)
