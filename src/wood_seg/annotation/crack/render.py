"""Images for the crack review page: old (blue dashed) vs new (red) crack outlines on real CT."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.redraw import _sl

R_FRACS = (0.3, 0.55, 0.8, 0.95)
OLD, NEW, CAND = ("deepskyblue", "--"), ("red", "-"), ("yellow", "-")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _outline(ax, mask, style, lw=0.7):
    m = np.asarray(mask, float)
    if m.size and m.min() != m.max():
        ax.contour(m, [0.5], colors=style[0], linestyles=style[1], linewidths=lw)


def _slice(vol, axis, z):
    return np.asarray(vol[_sl(axis, z, z + 1)]).squeeze(axis)


def qa_image(ct, old, new, axis, zooms, centre, radius, window, start, end, path: Path, case: str) -> Path:
    """Unrolled cylinders at R_FRACS of the log radius (log axis across, angle down) and three polar strips."""
    plt = _plt()
    sp = np.array([zooms[i] for i in range(3) if i != axis])
    zs = np.arange(start, end)
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    cyl = {f: [np.zeros((len(th), len(zs)), np.float32) for _ in range(3)] for f in R_FRACS}
    for j, z in enumerate(zs):
        if not (np.all(np.isfinite(centre[z])) and np.isfinite(radius[z])):
            continue
        c, o, n = _slice(ct, axis, z), _slice(old, axis, z), _slice(new, axis, z)
        for f in R_FRACS:
            r = f * radius[z]
            rows = centre[z][0] + r * np.sin(th) / sp[0]
            cols = centre[z][1] + r * np.cos(th) / sp[1]
            for k, (vol, order) in enumerate(((c, 1), (o, 0), (n, 0))):
                cyl[f][k][:, j] = ndi.map_coordinates(np.asarray(vol, np.float32), [rows, cols], order=order)
    picks = [int(start + q * (end - start)) for q in (0.25, 0.5, 0.75)]
    fig, axs = plt.subplots(len(R_FRACS) + 1, 3, figsize=(18, 4 * len(R_FRACS) + 6), dpi=60,
                            gridspec_kw={"height_ratios": [1] * len(R_FRACS) + [1.6]})
    for i, f in enumerate(R_FRACS):
        gs = axs[i, 0].get_gridspec()
        for a in axs[i]:
            a.remove()
        ax = fig.add_subplot(gs[i, :])
        img, o, n = cyl[f]
        ax.imshow(img, cmap="gray", vmin=window[0], vmax=window[1], aspect="auto", interpolation="nearest")
        _outline(ax, o, OLD)
        _outline(ax, n, NEW)
        ax.set_title(f"{case}: unrolled at {f:.2f} R (log axis across, angle down); blue dashed old, red new", fontsize=10)
        ax.axis("off")
    rr = np.arange(0.0, float(np.nanmax(radius)) + 5.0, 0.5)
    for ax, z in zip(axs[-1], picks):
        if not np.all(np.isfinite(centre[z])):
            ax.axis("off")
            continue
        R_, T_ = np.meshgrid(rr, th, indexing="ij")
        rows = centre[z][0] + R_ * np.sin(T_) / sp[0]
        cols = centre[z][1] + R_ * np.cos(T_) / sp[1]
        strips = [ndi.map_coordinates(np.asarray(_slice(v, axis, z), np.float32), [rows, cols], order=o)
                  for v, o in ((ct, 1), (old, 0), (new, 0))]
        ax.imshow(strips[0], cmap="gray", vmin=window[0], vmax=window[1], aspect="auto", interpolation="nearest")
        _outline(ax, strips[1], OLD)
        _outline(ax, strips[2], NEW)
        ax.set_title(f"slice {z}: polar strip (radius down, angle across)", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def crop(ct, masks: Sequence[Tuple[np.ndarray, Tuple[str, str]]], axis, zooms, point, window, path: Path, title: str,
         half_mm: float = 25.0, along_mm: float = 30.0) -> Path:
    """Cross-section and a plane along the log through *point*, each with the given outlines."""
    plt = _plt()
    inpl = [i for i in range(3) if i != axis]
    p = [int(round(x)) for x in point]
    h = [int(half_mm / zooms[i]) for i in inpl]
    idx = [None] * 3
    idx[axis] = p[axis]
    for i, hh in zip(inpl, h):
        idx[i] = slice(max(p[i] - hh, 0), p[i] + hh)
    idx = tuple(idx)
    L = int(along_mm / zooms[axis])
    lidx = [None] * 3
    lidx[axis] = slice(max(p[axis] - L, 0), p[axis] + L)
    lidx[inpl[0]] = p[inpl[0]]
    lidx[inpl[1]] = slice(max(p[inpl[1]] - h[1], 0), p[inpl[1]] + h[1])
    lidx = tuple(lidx)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), dpi=80, gridspec_kw={"width_ratios": [1, 1.3]})
    for ax, sel, name in ((axs[0], idx, "cross-section"), (axs[1], lidx, "along the log (horizontal)")):
        img = np.asarray(ct[sel], np.float32)
        ax.imshow(img, cmap="gray", vmin=window[0], vmax=window[1], interpolation="nearest", aspect="auto")
        for m, style in masks:
            _outline(ax, np.asarray(m[sel]), style)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def spot_points(old: np.ndarray, new: np.ndarray, axis: int, n: int = 6) -> List[List[int]]:
    """Up to *n* points where the redraw changed most, spread along the log."""
    diff = old ^ new
    per = diff.sum(axis=tuple(i for i in range(3) if i != axis))
    if not per.any():
        return []
    order = np.argsort(-per)
    picks: List[int] = []
    gap = max(len(per) // (3 * n), 5)
    for z in order:
        if per[z] == 0 or len(picks) == n:
            break
        if all(abs(int(z) - q) >= gap for q in picks):
            picks.append(int(z))
    pts = []
    for z in picks:
        sl = _slice(diff, axis, z)
        lab, k = ndi.label(sl, np.ones((3, 3), bool))
        big = int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
        r, c = (int(round(x)) for x in ndi.center_of_mass(lab == big))
        pt = [0, 0, 0]
        pt[axis] = z
        inpl = [i for i in range(3) if i != axis]
        pt[inpl[0]], pt[inpl[1]] = r, c
        pts.append(pt)
    return pts
