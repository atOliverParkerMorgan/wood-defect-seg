"""Round 15: one sheet per log that shows the WHOLE length: four planes through the axis (CT, labels), the bark and defect maps by angle, the
class areas per slice. python sheet15.py CASE OUT  (LABELS env; OUT/CASE_polar.npz from audit15.py)"""
import json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
case, out = sys.argv[1], Path(sys.argv[2])
RGB = {2: (1, .55, 0), 3: (.1, .85, .1), 4: (0, .75, .75), 5: (1, .1, .1), 6: (1, 0, 1), 7: (.5, .5, .5)}
meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text()); sx, sz = float(meta["zooms"][0]), float(meta["zooms"][2])
lab = np.asarray(nib.load(os.environ["LABELS"]).dataobj).astype(np.uint8); ct = nib.load(meta["ct"]).dataobj; ct = np.asarray(ct).astype(np.int16)
P = np.load(out / f"{case}_polar.npz"); cen = P["cen"]; Z = lab.shape[2]; H = 230
v = ct[:, :, Z // 2][lab[:, :, Z // 2] == 1]; md = np.median(v); lo, hi = md - 650, md + 420
fig, axs = plt.subplots(10, 1, figsize=(20, 25), gridspec_kw=dict(height_ratios=[2.2] * 8 + [1.7, 1.2]))
r = np.arange(-H, H); zi = np.arange(Z)
for n, deg in enumerate((0, 45, 90, 135)):
    t = np.deg2rad(deg); x = np.clip(np.rint(cen[:, 0] + r[:, None] * np.cos(t)).astype(int), 0, lab.shape[0] - 1); y = np.clip(np.rint(cen[:, 1] + r[:, None] * np.sin(t)).astype(int), 0, lab.shape[1] - 1)
    c, l = ct[x, y, zi], lab[x, y, zi]; g = np.clip((c.astype(float) - lo) / (hi - lo), 0, 1); a = np.repeat(g[..., None], 3, 2); b = a.copy()
    for k, col in RGB.items():
        b[l == k] = .55 * b[l == k] + .45 * np.array(col)
    for ax, im, s in ((axs[2 * n], a, "CT"), (axs[2 * n + 1], b, "labels")):
        ax.imshow(im, aspect="auto", interpolation="antialiased", extent=(0, Z, H, -H)); ax.set_ylabel(f"{deg} deg {s}", fontsize=8); ax.set_yticks([]); ax.set_xticks(range(0, Z, 100)); ax.tick_params(labelsize=7); ax.margins(0)
axs[0].set_title(f"{case}  wood {md:.0f} HU  dz {sz:.2f} mm   orange knot, green rot, teal bark, red crack, magenta insect, grey ignore", fontsize=10)
m = np.clip(P["thick"] / 15, 0, 1); im = np.repeat(m[..., None], 3, 2) * [.9, .9, .9]
for k, n in ((2, "knot"), (3, "rot"), (5, "crack"), (6, "insect")):
    q = P[n] > (2 if k in (2, 3) else 0); im[q] = .35 * im[q] + .65 * np.array(RGB[k])
im[P["thick"] < .5] = im[P["thick"] < .5] * .6 + [.0, .0, .35]
axs[8].imshow(im, aspect="auto", extent=(P["z"][0], P["z"][-1], 360, 0), interpolation="nearest"); axs[8].set_xlim(0, Z); axs[8].set_ylabel("angle: bark 0-15 mm (white=thick, blue=bare)", fontsize=7)
for k, col in list(RGB.items())[:5]:
    p = P["prof"][:, k]; axs[9].plot(p / max(p.max(), 1), color=col, lw=1)
axs[9].set_xlim(0, Z); axs[9].set_ylabel("class area / max", fontsize=7)
fig.subplots_adjust(left=.025, right=.995, top=.98, bottom=.015, hspace=.09); fig.savefig(out / f"{case}_sheet.png", dpi=80)
