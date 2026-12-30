"""Round 12 local inspection tool (laptop): crops of one log, CT | current labels, at full resolution.

The CT comes from data/annotation/r12/npy/CASE_ct.npy (memory-mapped) or data/release_ct/CASE_0000.nii.gz; the labels
from data/annotation/r12/after/CASE.nii.gz (the current state: base + final edits, made by after.py on the cluster)
or LABELS=<path>. A second label volume (B=<path>) adds a third column, e.g. the round-11 build to compare.
Every image goes to data/annotation/r12/look/.

  python look.py xs CASE z1,z2,.. [x0:x1,y0:y1]     cross-sections (crop optional)
  python look.py long CASE x|y POS z0:z1 [a0:a1]    plane along the log at x=POS or y=POS (a0:a1 crops the other axis)
  python look.py polar CASE z0:z1 a0:a1 [depth_mm]  rim unrolled: rows depth under the outline, columns angle,
                                                    one row of panels per 4 slices (polar.py angles)
  python look.py stack CASE z x y half [n] [step]   n slices around z, every step, crop of half-width half
WIN=lo,hi sets the CT window (default -1000,0; knots and dense wood: WIN=-400,600).
Colours: teal bark, orange knot, green rot, red crack, magenta insect, grey ignore.
"""
import os
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path.home() / "wood-defect-seg"
R12 = REPO / "data/annotation/r12"
OUT = R12 / "look"
OUT.mkdir(parents=True, exist_ok=True)
COL = {0: (0, 0, 0, 0), 1: (0, 0, 0, 0), 2: (1, .55, 0, .5), 3: (.1, .85, .1, .55), 4: (0, .7, .7, .42),
       5: (1, 0, 0, .75), 6: (1, 0, 1, .8), 7: (.5, .5, .5, .45)}
LUT = np.array([COL[i] for i in range(8)], float)


def ct_of(case):
    p = R12 / "npy" / f"{case}_ct.npy"
    if p.exists():
        return np.load(p, mmap_mode="r")
    return np.asarray(nib.load(str(REPO / "data/release_ct" / f"{case}_0000.nii.gz")).dataobj)  # whole: slicing a .gz is slow


def lab_of(case, path=None):
    p = path or os.environ.get("LABELS") or str(R12 / "after" / f"{case}.nii.gz")
    if p.endswith(".npy"):
        return np.load(p, mmap_mode="r")
    return np.asarray(nib.load(p).dataobj).astype(np.uint8)


WIN = [float(v) for v in os.environ.get("WIN", "-1000,0").split(",")]  # CT window; knots: WIN=-400,600


def show(ax, ct, lab, title, aspect=1.0):
    ax.imshow(np.clip((np.asarray(ct, float) - WIN[0]) / (WIN[1] - WIN[0]), 0, 1).T, cmap="gray", vmin=0, vmax=1,
              interpolation="nearest", aspect=aspect)
    if lab is not None:
        ax.imshow(LUT[np.asarray(lab)].transpose(1, 0, 2), interpolation="nearest", aspect=aspect)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def labs(case):
    out = [("now", lab_of(case))]
    if os.environ.get("B"):
        out.append(("B", lab_of(case, os.environ["B"])))
    return out


def rng(s):
    a, b = s.split(":")
    return int(a), int(b)


def xs(case, zs, crop=None):
    ct, L = ct_of(case), labs(case)
    zs = [int(v) for v in zs.split(",")]
    nc = 1 + len(L)
    fig, axs = plt.subplots(len(zs), nc, figsize=(6 * nc, 6 * len(zs)), squeeze=False)
    for i, z in enumerate(zs):
        if crop:
            (x0, x1), (y0, y1) = (rng(v) for v in crop.split(","))
        else:
            m = np.nonzero((L[0][1][:, :, z] > 0) & (L[0][1][:, :, z] < 7))
            x0, x1, y0, y1 = m[0].min(), m[0].max() + 1, m[1].min(), m[1].max() + 1
        c2 = np.asarray(ct[x0:x1, y0:y1, z])
        show(axs[i, 0], c2, None, f"{case} z{z} CT x{x0}:{x1} y{y0}:{y1}")
        for j, (n, l) in enumerate(L, 1):
            show(axs[i, j], c2, l[x0:x1, y0:y1, z], f"z{z} {n}")
    fig.tight_layout()
    f = OUT / f"{case}_xs_{zs[0]}_{zs[-1]}{'_' + crop.replace(':', '-').replace(',', '_') if crop else ''}.png"
    fig.savefig(f, dpi=70); print(f)


def long(case, axis, pos, zr, ar=None):
    ct, L = ct_of(case), labs(case)
    z0, z1 = rng(zr); pos = int(pos)
    a0, a1 = rng(ar) if ar else (0, ct.shape[1 if axis == "x" else 0])
    def cut(v):
        return np.asarray(v[pos, a0:a1, z0:z1] if axis == "x" else v[a0:a1, pos, z0:z1])
    c2 = cut(ct)
    nr = 1 + len(L)
    fig, axs = plt.subplots(nr, 1, figsize=(min(30, 4 + (z1 - z0) / 25), 3.2 * nr), squeeze=False)
    # rows: the other in-plane axis, columns z; z is 0.4 mm, in-plane ~0.7 mm: stretch columns by the ratio
    show(axs[0, 0], c2.T, None, f"{case} {axis}={pos} z{z0}:{z1} (rows {'y' if axis == 'x' else 'x'} {a0}:{a1})")
    for j, (n, l) in enumerate(L, 1):
        show(axs[j, 0], c2.T, cut(l).T, n)
    for a in axs[:, 0]:  # rows: the in-plane axis, columns: z
        a.set_yticks(np.arange(0, a1 - a0, 50)); a.set_yticklabels(np.arange(a0, a1, 50), fontsize=6)
        a.set_xticks(np.arange(0, z1 - z0, 50)); a.set_xticklabels(np.arange(z0, z1, 50), fontsize=6)
    fig.tight_layout()
    f = OUT / f"{case}_long_{axis}{pos}_{z0}_{z1}.png"
    fig.savefig(f, dpi=70); print(f)


def polar(case, zr, ar, step="4"):
    """Rows: depth 0-35 mm under the outline (top = surface); columns: angle a0..a1 (polar.py, X = cx + cos θ R)."""
    sys.path.insert(0, str(Path(__file__).parent))
    import polar as P  # noqa: E402
    ct, L = ct_of(case), labs(case)
    sp = float(nib.load(str(R12 / "after" / f"{case}.nii.gz")).header.get_zooms()[0])
    z0, z1 = rng(zr); a0, a1 = rng(ar)
    zs = list(range(z0, z1 + 1, int(step)))
    sel = slice(a0 * P.NA // 360, a1 * P.NA // 360)
    fig, axs = plt.subplots(len(zs), 1 + len(L), figsize=(6 * (1 + len(L)), 1.6 * len(zs)), squeeze=False)
    for i, z in enumerate(zs):
        c2 = np.asarray(ct[:, :, z])
        for j, (n, l) in enumerate(L):
            pc, pl, _ = P.unwrap(c2, np.asarray(l[:, :, z]), sp)
            if j == 0:
                axs[i, 0].imshow(np.clip((pc[:, sel] + 1000) / 1000, 0, 1), cmap="gray", aspect="auto",
                                 interpolation="nearest", extent=[a0, a1, P.D_MM, 0])
                axs[i, 0].set_ylabel(f"z{z}", fontsize=7)
            ax = axs[i, j + 1]
            ax.imshow(np.clip((pc[:, sel] + 1000) / 1000, 0, 1), cmap="gray", aspect="auto", interpolation="nearest",
                      extent=[a0, a1, P.D_MM, 0])
            ax.imshow(LUT[pl[:, sel]], aspect="auto", interpolation="nearest", extent=[a0, a1, P.D_MM, 0])
            ax.set_title(n if i == 0 else "", fontsize=8)
        for ax in axs[i]:
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    f = OUT / f"{case}_polar_{z0}_{z1}_a{a0}_{a1}.png"
    fig.savefig(f, dpi=65); print(f)


def stack(case, z, x, y, half, n="9", step="2"):
    ct, L = ct_of(case), labs(case)
    z, x, y, half, n, step = (int(v) for v in (z, x, y, half, n, step))
    zs = [z + step * (k - n // 2) for k in range(n)]
    bx, by = slice(max(x - half, 0), x + half), slice(max(y - half, 0), y + half)
    fig, axs = plt.subplots(1 + len(L), n, figsize=(2.6 * n, 2.7 * (1 + len(L))), squeeze=False)
    for k, zz in enumerate(zs):
        c2 = np.asarray(ct[bx, by, zz])
        show(axs[0, k], c2, None, f"z{zz}")
        for j, (nm, l) in enumerate(L, 1):
            show(axs[j, k], c2, l[bx, by, zz], nm)
    fig.tight_layout()
    f = OUT / f"{case}_stack_z{z}_x{x}_y{y}.png"
    fig.savefig(f, dpi=70); print(f)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"xs": xs, "long": long, "polar": polar, "stack": stack}[cmd](*args)
