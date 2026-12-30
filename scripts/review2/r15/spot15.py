"""Round 15, laptop: one place in several sections and planes, before and (with EDIT=file.npz) after.
python spot15.py OUT.png CASE x y half win z,z,z,... [px,px y-planes] ; win k b c"""
import os, sys
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r13"))
from steps_view import pan, RGB
D = Path.home() / "wood-defect-seg/data"; C = Path.home() / ".cache/claude-big/r15lab"
WIN = dict(k=(-350, 350), c=(-1000, 200), b=(-700, 250))
def ct_(c): return np.load(D / f"annotation/r12/npy/{c}_ct.npy", mmap_mode="r")
def lab_(c):
    f = C / f"{c}.npy"
    if not f.exists(): np.save(f, np.asarray(nib.load(str(C / f"{c}.nii.gz")).dataobj).astype(np.uint8))
    return np.load(f, mmap_mode="r")
def pins_(c):
    f = D / f"annotation/r13/pins/{c}.npz"; return np.load(f)["p"].astype(int) if f.exists() else np.zeros((0, 4), int)
def edited(c, box, lab, files):
    a = np.array(lab[box])
    for f in files:
        e = np.load(f); i = [e[k].astype(int) for k in "xyz"]; m = np.all([(v >= s.start) & (v < s.stop) for v, s in zip(i, box)], 0); j = tuple(v[m] - s.start for v, s in zip(i, box))
        ok = a[j] == e["was"][m]; a[tuple(v[ok] for v in j)] = e["to"][m][ok]
    return a
if __name__ == "__main__":
    out, c, x, y, h, win, zs = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]), WIN[sys.argv[6]], [int(v) for v in sys.argv[7].split(",")]
    ct, lab, P = ct_(c), lab_(c), pins_(c); files = [f for f in os.environ.get("EDIT", "").split(",") if f]; nr = 3 if files else 2
    lo, hi = max(min(zs) - int(os.environ.get("PAD", 30)), 0), min(max(zs) + int(os.environ.get("PAD", 30)), lab.shape[2]); b = (slice(max(x - h, 0), min(x + h, 512)), slice(max(y - h, 0), min(y + h, 512)), slice(lo, hi))
    v, l0 = np.array(ct[b]), np.array(lab[b]); L = [l0] + ([edited(c, b, lab, files)] if files else [])
    n = len(zs) + 2; fig, axs = plt.subplots(nr, n, figsize=(2.9 * n, 3.0 * nr), squeeze=False); p = P[((P[:, :3] >= [s.start for s in b]) & (P[:, :3] < [s.stop for s in b])).all(1)] - [b[0].start, b[1].start, lo, 0]
    dot = lambda ax, q, i, j: ax.scatter(q[:, j], q[:, i], s=8, c=[RGB.get(int(k), (1, 1, 0)) for k in q[:, 3]], edgecolors="w", linewidths=.4)
    px, py = x - b[0].start, y - b[1].start
    for j, z in enumerate(zs):
        pan(axs[0, j], v[:, :, z - lo], None, win, 1, f"{c} z{z}")
        for r, l in enumerate(L, 1): pan(axs[r, j], v[:, :, z - lo], l[:, :, z - lo], win, 1, f"x{b[0].start}+ y{b[1].start}+"); dot(axs[r, j], p[abs(p[:, 2] - z + lo) <= 1], 0, 1)
    for j, (g, t, o, w) in enumerate((((slice(None), py), f"y={y} z{lo}-{hi}", 1, 0), ((px, slice(None)), f"x={x}", 0, 1)), len(zs)):
        pan(axs[0, j], v[g], None, win, "auto", t)
        for r, l in enumerate(L, 1): pan(axs[r, j], v[g], l[g], win, "auto", "labels" if r == 1 else "after"); dot(axs[r, j], p[abs(p[:, o] - (px, py)[o]) <= 2], w, 2)
    fig.tight_layout(); fig.savefig(out, dpi=62)
