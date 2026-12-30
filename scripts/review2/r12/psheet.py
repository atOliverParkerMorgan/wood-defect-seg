"""Crop sheet of pieces: python psheet.py CASE pieces.npz pieces.csv "query" n tag [seed]
Per piece: CT cross-section at its median z | labels + piece (cyan) | plane along the log through the piece."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from view import rgba, R  # noqa: E402

case, pp, pc, q, n, tag = sys.argv[1:7]
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
ct = np.load(R / "npy" / f"{case}_ct.npy", mmap_mode="r")
lab = np.load(__import__("os").environ.get("LAB", str(R / "npy" / f"{case}_lab.npy")), mmap_mode="r")
d = np.load(pp)
xyz = d["xyz"].astype(np.int64)
pl = d["lab"]
df = pd.read_csv(pc)
sel = df.query(q) if q != "all" else df
sel = sel.sample(min(int(n), len(sel)), random_state=seed).sort_values("z")
H = 32
ZH = 60
fig, axs = plt.subplots(len(sel), 3, figsize=(12, 3.3 * len(sel)), gridspec_kw={"width_ratios": [1, 1, 2]})
axs = np.atleast_2d(axs)
for r, (_, p) in enumerate(sel.iterrows()):
    pts = xyz[pl == p.id]
    z = int(p.z)
    on = pts[pts[:, 2] == z]
    cx, cy = (int(np.median(on[:, 0])), int(np.median(on[:, 1]))) if len(on) else (int(p.x), int(p.y))
    sx, sy = slice(max(cx - H, 0), cx + H), slice(max(cy - H, 0), cy + H)
    c2 = np.asarray(ct[sx, sy, z]).astype(float)
    l2 = np.asarray(lab[sx, sy, z])
    m2 = np.zeros(l2.shape, bool)
    q2 = on - [sx.start, sy.start, 0]
    ok = (q2[:, 0] < m2.shape[0]) & (q2[:, 1] < m2.shape[1])
    m2[q2[ok, 0], q2[ok, 1]] = True
    g = np.clip((c2 + 1000) / 900, 0, 1).T
    axs[r, 0].imshow(g, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axs[r, 1].imshow(g, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ov = rgba(l2)
    ov[m2] = (0, 1, 1, .8)
    axs[r, 1].imshow(ov.transpose(1, 0, 2), interpolation="nearest")
    # plane along the log: through cx, rows y, cols z
    z0, z1 = max(z - ZH, 0), min(z + ZH, ct.shape[2])
    c3 = np.asarray(ct[cx, sy, z0:z1]).astype(float)
    l3 = np.asarray(lab[cx, sy, z0:z1])
    m3 = np.zeros(l3.shape, bool)
    pp3 = pts[pts[:, 0] == cx]
    q3 = pp3[:, 1:] - [sy.start, z0]
    ok = (q3[:, 0] >= 0) & (q3[:, 0] < m3.shape[0]) & (q3[:, 1] >= 0) & (q3[:, 1] < m3.shape[1])
    m3[q3[ok, 0], q3[ok, 1]] = True
    axs[r, 2].imshow(np.clip((c3 + 1000) / 900, 0, 1), cmap="gray", aspect=0.756 / 0.4 * 0 + 0.4 / 0.756 * 0 + 1.89,
                     interpolation="nearest")
    ov3 = rgba(l3)
    ov3[m3] = (0, 1, 1, .8)
    axs[r, 2].imshow(ov3, aspect=1.89, interpolation="nearest", alpha=0.6)
    axs[r, 0].set_title(f"#{int(p.id)} z{z} x{cx} y{cy} {p.cm3}cm3 ez{p.ext_z} bg{p.nb_bg}", fontsize=7)
    axs[r, 2].set_title(f"x={cx} plane z{z0}-{z1}", fontsize=7)
    for a in axs[r]:
        a.axis("off")
fig.tight_layout()
out = R / "img" / f"{case}_ps_{tag}.png"
fig.savefig(out, dpi=int(__import__("os").environ.get("DPI", 55)))
print(out)
