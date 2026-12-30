"""Polar strips of a log's outer layer: depth 0..D mm below the outline (rows), angle 0..360 (columns), CT and labels.

  python polar.py CASE z1,z2,... [labels.npy] [tag]
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from view import rgba  # noqa: E402

D_MM = 35.0
NA = 1440


def unwrap(ct2, lab2, sp, thr=-628):
    log = ndi.binary_fill_holes(ndi.binary_closing(ct2 > thr, iterations=3))
    lb, n = ndi.label(log)
    if n > 1:
        log = lb == (np.argmax(np.bincount(lb.ravel())[1:]) + 1)
    cx, cy = [float(v) for v in ndi.center_of_mass(log)]
    th = np.linspace(0, 2 * np.pi, NA, endpoint=False)
    rmax = 300
    rs = np.arange(0, rmax, 0.5)
    X = cx + np.cos(th)[None, :] * rs[:, None]
    Y = cy + np.sin(th)[None, :] * rs[:, None]
    inside = ndi.map_coordinates(log.astype(np.float32), [X, Y], order=0, cval=0) > 0.5
    # outline radius per angle: last inside sample
    rout = np.array([rs[np.nonzero(inside[:, j])[0].max()] if inside[:, j].any() else 0 for j in range(NA)])
    rout = ndi.median_filter(rout, 9, mode="wrap")
    d = np.arange(0, D_MM / sp, 0.5)                       # voxel steps below the outline
    RR = rout[None, :] - d[:, None]
    X = cx + np.cos(th)[None, :] * RR
    Y = cy + np.sin(th)[None, :] * RR
    c = ndi.map_coordinates(ct2.astype(np.float32), [X, Y], order=1)
    lab = ndi.map_coordinates(lab2, [X, Y], order=0)
    return c, lab, (cx, cy, rout, th)


def strips(case, zs, labels=None, tag="", win=(-900, -50)):
    ct = np.load(R / "npy" / f"{case}_ct.npy", mmap_mode="r")
    lab = np.load(labels or R / "npy" / f"{case}_lab.npy", mmap_mode="r")
    sp = 0.756 if case == "DUB_36" else 0.678
    fig, axs = plt.subplots(len(zs) * 2, 1, figsize=(24, 2.6 * len(zs) * 2))
    for i, z in enumerate(zs):
        c, l, _ = unwrap(np.asarray(ct[:, :, z]), np.asarray(lab[:, :, z]), sp)
        g = np.clip((c - win[0]) / (win[1] - win[0]), 0, 1)
        for k, ax in enumerate(axs[2 * i: 2 * i + 2]):
            ax.imshow(g, cmap="gray", aspect="auto", interpolation="nearest", extent=[0, 360, D_MM, 0])
            if k:
                ax.imshow(rgba(l), aspect="auto", interpolation="nearest", extent=[0, 360, D_MM, 0])
            ax.set_ylabel(f"z{z} mm", fontsize=8)
            ax.set_xticks(range(0, 361, 15))
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    out = R / "img" / f"{case}_polar{tag}_{zs[0]}_{zs[-1]}.png"
    fig.savefig(out, dpi=60)
    print(out)


if __name__ == "__main__":
    strips(sys.argv[1], [int(v) for v in sys.argv[2].split(",")], sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None,
           sys.argv[4] if len(sys.argv) > 4 else "")
