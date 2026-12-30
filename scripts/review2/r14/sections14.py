"""Round 14: one place in many cross-sections, CT above labels, with the author's pins. python sections14.py OUT.png CASE:x:y:half:z0:z1:step ..."""
import os, sys
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r13"))
from steps_view import load_ct, pan, RGB
LAB = Path(os.environ["LABDIR"]); PINS = Path(os.environ["PINS"]); N = 9
it = [a.split(":") for a in sys.argv[2:]]; case = it[0][0]
ct = load_ct(case); lab = np.asarray(nib.load(str(LAB / f"{case}.nii.gz")).dataobj).astype(np.uint8)
f = PINS / f"{case}.npz"; P = np.load(f)["p"] if f.exists() else np.zeros((0, 4), int)
fig, axs = plt.subplots(2 * len(it), N, figsize=(2.6 * N, 5.4 * len(it)), squeeze=False)
for a in axs.flat: a.axis("off")
for i, a in enumerate(it):
    x, y, h, z0, z1, st = map(int, a[1:7]); g = (slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h)); win = tuple(map(int, os.environ.get("WIN", "-1000,200").split(",")))
    near = P[(abs(P[:, 0] - x) < h) & (abs(P[:, 1] - y) < h) & (P[:, 2] >= z0 - 5) & (P[:, 2] <= z1 + 5)]
    print(case, a[1:], "pins near:", {int(k): (int((near[:, 3] == k).sum()), near[near[:, 3] == k][:, 2].min().item(), near[near[:, 3] == k][:, 2].max().item()) for k in np.unique(near[:, 3])}, flush=True)
    for j, z in enumerate(range(z0, min(z1, lab.shape[2]), st)[:N]):
        pan(axs[2 * i, j], ct[g[0], g[1], z], None, win, 1, f"{case} z{z}"); pan(axs[2 * i + 1, j], ct[g[0], g[1], z], lab[g[0], g[1], z], win, 1, f"x{x} y{y}")
        q = near[abs(near[:, 2] - z) <= 2]
        axs[2 * i + 1, j].scatter(q[:, 1] - g[1].start, q[:, 0] - g[0].start, s=9, c=[RGB.get(int(k), (1, 1, 0)) for k in q[:, 3]], edgecolors="w", linewidths=.4)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=70)
