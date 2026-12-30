"""Round 15, laptop: contact sheets of the places of lost15.py: CT | release 2026-12-02 | now, with the lost points. python lost_sheet15.py DIR OUTPREFIX LOG:n LOG:n ..."""
import sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from spot15 import ct_, lab_, edited, WIN, RGB
from steps_view import pan
from lost_places15 import places
D = Path(sys.argv[1]); FIN = Path.home() / "wood-defect-seg/data/annotation/r15/final/all"; it = sys.argv[3:]; N = 12
for s in range(0, len(it), N):
    fig, axs = plt.subplots(6, 6, figsize=(21, 21)); axs = axs.reshape(-1, 3); [a.axis("off") for a in axs.ravel()]
    for r, w in enumerate(it[s:s + N]):
        c, i = w.split(":"); q = places(np.load(D / f"{c}_lost.npz")["p"])[int(i)]; zs, n = np.unique(q[:, 2], return_counts=True); z = int(zs[n.argmax()]); q = q[q[:, 2] == z]; m = 14
        x0, x1, y0, y1 = max(q[:, 0].min() - m, 0), min(q[:, 0].max() + m, 512), max(q[:, 1].min() - m, 0), min(q[:, 1].max() + m, 512); h = max(x1 - x0, y1 - y0, 50); cx, cy = (x0 + x1) // 2, (y0 + y1) // 2; b = (slice(max(cx - h // 2, 0), min(cx + h // 2, 512)), slice(max(cy - h // 2, 0), min(cy + h // 2, 512)), slice(z, z + 1))
        ct, now = np.array(ct_(c)[b])[..., 0], edited(c, b, lab_(c), [FIN / f"{c}.npz"]); old = now.copy(); e = np.load(D / f"{c}_old.npz"); k = (e["z"] == z) & (e["x"] >= b[0].start) & (e["x"] < b[0].stop) & (e["y"] >= b[1].start) & (e["y"] < b[1].stop); old[e["x"][k].astype(int) - b[0].start, e["y"][k].astype(int) - b[1].start, 0] = e["to"][k]
        for a, l, t in zip(axs[r], (None, old[..., 0], now[..., 0]), (f"{w} z{z} x{b[0].start} y{b[1].start}", "2026-12-02", "now")):
            pan(a, ct, l, WIN["c"], 1, t)
            if l is not None: a.scatter(q[:, 1] - b[1].start, q[:, 0] - b[0].start, s=14, c=[RGB.get(int(q[0, 3]), (1, 1, 0))], edgecolors="w", linewidths=.4)
    fig.tight_layout(pad=.4); fig.savefig(f"{sys.argv[2]}{s // N}.png", dpi=60); plt.close(fig)
