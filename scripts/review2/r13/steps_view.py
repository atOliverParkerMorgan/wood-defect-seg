"""Round 13: planes along the log and the two sections at label steps. python steps_view.py OUT.png CASE:z:x:y[:k] ..."""
import os, sys
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path.home() / "wood-defect-seg/data/annotation/r12"
LAB = Path(os.environ.get("LABDIR", R / "after"))
RGB = {2: (1, .55, 0), 3: (.1, .85, .1), 4: (0, .75, .75), 5: (1, .1, .1), 6: (1, 0, 1), 7: (.5, .5, .5)}
def load_ct(case):
    f = R / "npy" / f"{case}_ct.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    import json                                                       # on the cluster: from the case's meta.json
    return np.asarray(nib.load(json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())["ct"]).dataobj).astype(np.int16)
def pan(ax, c, l, win, asp, t, mark=None):
    ax.imshow(np.clip((np.asarray(c, float) - win[0]) / (win[1] - win[0]), 0, 1), cmap="gray", vmin=0, vmax=1, aspect=asp)
    if l is not None:
        for k, col in RGB.items():
            m = np.asarray(l) == k
            if m.any():
                a = np.zeros(m.shape + (4,)); a[m] = (*col, .25); ax.imshow(a, aspect=asp, interpolation="nearest")
                if not m.all(): ax.contour(m, [.5], colors=[col], linewidths=.9)
    if mark is not None: ax.axvline(mark, color="yellow", lw=.5, ls=":")
    ax.set_title(t, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
if __name__ == "__main__":
    it = [a.split(":") for a in sys.argv[2:]]
    fig, axs = plt.subplots(len(it), 6, figsize=(19, 3.3 * len(it)), squeeze=False)
    cache = (None, None, None); h = int(os.environ.get("HALF", 75)); dz = int(os.environ.get("DZ", 110))
    for r, a in zip(axs, it):
        case, z, x, y = a[0], *map(int, a[1:4]); knot = len(a) > 4
        if cache[0] != case:
            cache = (case, load_ct(case), np.asarray(nib.load(str(LAB / f"{case}.nii.gz")).dataobj).astype(np.uint8))
        _, ct, lab = cache; asp = .75 / .4
        win = (-350, 350) if knot else (-1000, 200)
        zz = slice(max(z - dz, 0), z + dz); wx, wy = slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h); mk = z - zz.start + .5
        pan(r[0], ct[wx, y, zz], None, win, asp, f"{case} plane y={y}, z{zz.start}+", mk); pan(r[1], ct[wx, y, zz], lab[wx, y, zz], win, asp, "labels", mk)
        pan(r[2], ct[x, wy, zz], None, win, asp, f"plane x={x}", mk); pan(r[3], ct[x, wy, zz], lab[x, wy, zz], win, asp, "labels", mk)
        pan(r[4], ct[wx, wy, z - 2], lab[wx, wy, z - 2], win, 1, f"section z{z - 2}"); pan(r[5], ct[wx, wy, z + 3], lab[wx, wy, z + 3], win, 1, f"section z{z + 3}")
    fig.tight_layout(); fig.savefig(sys.argv[1], dpi=58)
