"""Round 15: one row a place. Two planes along the log and three sections, CT beside labels, the author's pins as dots.
python place15.py OUT.png CASE:x:y:z[:win][:dz] ...    win k knot, c crack/air (default), b bark; dz slices between the sections (default 12)
LABDIR: labels; HALF: half width in voxels; SPAN: slices each side"""
import json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.home() / "r13"))
from steps_view import load_ct, pan, RGB
LAB = Path(os.environ.get("LABDIR", Path.home() / "r14b/after")); PINS = Path.home() / "r13/pins"
WIN = dict(k=(-350, 350), c=(-1000, 200), b=(-700, 250)); H = int(os.environ.get("HALF", 60)); SP = int(os.environ.get("SPAN", 120))
it = [a.split(":") for a in sys.argv[2:]]
fig, axs = plt.subplots(len(it), 10, figsize=(27, 3.0 * len(it)), squeeze=False, gridspec_kw=dict(width_ratios=[1.6] * 4 + [1] * 6)); cache = [None] * 3
for r, a in zip(axs, it):
    case, x, y, z = a[0], *map(int, a[1:4]); win = WIN[a[4] if len(a) > 4 else "c"]; d = int(a[5]) if len(a) > 5 else 12
    if cache[0] != case: cache = [case, load_ct(case), np.asarray(nib.load(str(LAB / f"{case}.nii.gz")).dataobj).astype(np.uint8)]
    _, ct, lab = cache; f = PINS / f"{case}.npz"; P = np.load(f)["p"] if f.exists() else np.zeros((0, 4), int)
    zz, wx, wy = slice(max(z - SP, 0), z + SP), slice(max(x - H, 0), x + H), slice(max(y - H, 0), y + H); asp = .4 / .7
    def dots(ax, q, u, v): ax.scatter(u, v, s=7, c=[RGB.get(int(k), (1, 1, 0)) for k in q[:, 3]], edgecolors="w", linewidths=.4)
    for i, (sl, nm, o) in enumerate((((wx, y, zz), f"y={y}", 1), ((x, wy, zz), f"x={x}", 0))):
        pan(r[2 * i], ct[sl], None, win, 1 / asp, f"{case} {nm} z{zz.start}+", z - zz.start); pan(r[2 * i + 1], ct[sl], lab[sl], win, 1 / asp, f"labels, mark z{z}", z - zz.start)
        q = P[(abs(P[:, o] - (y, x)[i]) <= 3) & (P[:, 2] >= zz.start) & (P[:, 2] < zz.stop) & (abs(P[:, 1 - o] - (x, y)[i]) < H)]; dots(r[2 * i + 1], q, q[:, 2] - zz.start, q[:, 1 - o] - (wx, wy)[i].start)
    for i, k in enumerate((z - d, z, z + d)):
        k = min(max(k, 0), ct.shape[2] - 1); pan(r[4 + 2 * i], ct[wx, wy, k], None, win, 1, f"z{k}"); pan(r[5 + 2 * i], ct[wx, wy, k], lab[wx, wy, k], win, 1, f"x{x} y{y}")
        q = P[(abs(P[:, 2] - k) <= 2) & (abs(P[:, 0] - x) < H) & (abs(P[:, 1] - y) < H)]; dots(r[5 + 2 * i], q, q[:, 1] - wy.start, q[:, 0] - wx.start)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=62)
