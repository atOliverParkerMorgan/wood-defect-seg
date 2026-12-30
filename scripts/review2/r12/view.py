"""Views of a log for the DUB_35/36 fixes (round 12). CT and labels as memory-mapped npy (x, y, z).

  python view.py profile CASE                      class volume per slice (cm3 per 10 slices) -> png
  python view.py sections CASE z1,z2,...  [crop]   cross-sections CT | labels; crop = x0:x1,y0:y1
  python view.py plane CASE axis pos [z0:z1]       plane along the log (axis 0: x=pos, axis 1: y=pos)
  python view.py tile CASE z x y half [n]          zoom: n slices around z, CT | labels, half-width half
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1]
OUT = R / "img"
OUT.mkdir(exist_ok=True)
COL = {0: (0, 0, 0, 0), 1: (0, 0, 0, 0), 2: (1, .55, 0, .55), 3: (.1, .85, .1, .55), 4: (0, .7, .7, .45),
       5: (1, 0, 0, .7), 6: (1, 0, 1, .75), 7: (.5, .5, .5, .4)}
NAMES = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"]


def load(case, labels="npy"):
    ct = np.load(R / "npy" / f"{case}_ct.npy", mmap_mode="r")
    lab = np.load(R / labels / f"{case}_lab.npy", mmap_mode="r") if labels == "npy" else np.load(labels, mmap_mode="r")
    return ct, lab


def rgba(l):
    lut = np.array([COL[i] for i in range(8)], float)
    return lut[l]


def show(ax, ct, l, title=""):
    ax.imshow(np.clip((ct.astype(float) + 1000) / 1000, 0, 1).T, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    if l is not None:
        ax.imshow(rgba(l).transpose(1, 0, 2), interpolation="nearest")
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def profile(case):
    ct, lab = load(case)
    nz = lab.shape[2]
    out = np.zeros((nz, 8))
    for z in range(nz):
        out[z] = np.bincount(np.asarray(lab[:, :, z]).ravel(), minlength=8)[:8]
    np.save(OUT / f"{case}_profile.npy", out)
    fig, axs = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    for ax, k in zip(axs, [3, 5, 6, 4]):
        ax.plot(out[:, k]); ax.set_ylabel(NAMES[k])
    axs[-1].set_xlabel("z")
    fig.suptitle(case)
    fig.savefig(OUT / f"{case}_profile.png", dpi=80)


def sections(case, zs, crop=None, labels="npy", tag=""):
    ct, lab = load(case, labels)
    sx = sy = slice(None)
    if crop:
        (x0, x1), (y0, y1) = [map(int, p.split(":")) for p in crop.split(",")]
        sx, sy = slice(x0, x1), slice(y0, y1)
    n = len(zs)
    cols = min(n, 4 if not crop else 2)
    rows = -(-n // cols)
    fig, axs = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 4, rows * 4))
    axs = np.atleast_2d(axs)
    for i, z in enumerate(zs):
        r, c = divmod(i, cols)
        c2 = np.asarray(ct[sx, sy, z]); l2 = np.asarray(lab[sx, sy, z])
        show(axs[r, 2 * c], c2, None, f"{case} z{z} CT")
        show(axs[r, 2 * c + 1], c2, l2, f"z{z} labels")
    for ax in axs.ravel()[n * 2:]:
        ax.axis("off")
    fig.tight_layout()
    name = OUT / f"{case}_sec{tag}_{zs[0]}_{zs[-1]}{("_" + crop.replace(":", "-").replace(",", "_")) if crop else ""}.png"
    fig.savefig(name, dpi=110 if crop else 70)
    print(name)


def plane(case, axis, pos, zr=None, labels="npy", tag=""):
    ct, lab = load(case, labels)
    z0, z1 = (0, lab.shape[2]) if not zr else map(int, zr.split(":"))
    if axis == 0:
        c2, l2 = np.asarray(ct[pos, :, z0:z1]), np.asarray(lab[pos, :, z0:z1])
    else:
        c2, l2 = np.asarray(ct[:, pos, z0:z1]), np.asarray(lab[:, pos, z0:z1])
    # rows = z (stretched 0.4 mm), shown with aspect so mm are square
    fig, axs = plt.subplots(2, 1, figsize=(18, 9))
    for ax, l in zip(axs, [None, l2]):
        ax.imshow(np.clip((c2.astype(float) + 1000) / 1000, 0, 1), cmap="gray",
                  interpolation="nearest", extent=[z0, z1, c2.shape[0], 0])
        if l is not None:
            ax.imshow(rgba(l), interpolation="nearest", extent=[z0, z1, c2.shape[0], 0])
        ax.set_aspect(0.756 / 0.4)
    axs[0].set_title(f"{case} plane axis{axis}={pos} z{z0}-{z1}")
    fig.tight_layout()
    name = OUT / f"{case}_plane{tag}_a{axis}_{pos}_{z0}_{z1}.png"
    fig.savefig(name, dpi=70)
    print(name)


def tile(case, z, x, y, half, n=1, step=4, labels="npy", tag=""):
    ct, lab = load(case, labels)
    zs = [z + (i - n // 2) * step for i in range(n)]
    fig, axs = plt.subplots(n, 2, figsize=(10, 5 * n))
    axs = np.atleast_2d(axs)
    for i, zz in enumerate(zs):
        sx, sy = slice(x - half, x + half), slice(y - half, y + half)
        c2 = np.asarray(ct[sx, sy, zz]); l2 = np.asarray(lab[sx, sy, zz])
        show(axs[i, 0], c2, None, f"z{zz} CT x{x - half}.. y{y - half}..")
        show(axs[i, 1], c2, l2, "labels")
    fig.tight_layout()
    name = OUT / f"{case}_tile{tag}_{z}_{x}_{y}.png"
    fig.savefig(name, dpi=80)
    print(name)


if __name__ == "__main__":
    cmd, case = sys.argv[1], sys.argv[2]
    if cmd == "profile":
        profile(case)
    elif cmd == "sections":
        sections(case, [int(v) for v in sys.argv[3].split(",")], sys.argv[4] if len(sys.argv) > 4 else None)
    elif cmd == "plane":
        plane(case, int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
    elif cmd == "tile":
        a = [int(v) for v in sys.argv[3:]]
        tile(case, *a)
