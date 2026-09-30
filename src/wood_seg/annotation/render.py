"""Review images: three orthogonal views through one component, with and without its outline."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

from wood_seg import config
from wood_seg.annotation.volumes import REVIEW_CLASSES

SCALE_MM = 5.0
MIN_MARGIN_MM = 6.0


def crop_slices(rec: dict, shape: Sequence[int], zooms: Sequence[float]) -> tuple:
    extent = max((b - a) * z for (a, b), z in zip(rec["bbox"], zooms))
    margin = max(MIN_MARGIN_MM, 0.5 * extent)
    return tuple(
        slice(max(a - math.ceil(margin / z), 0), min(b + math.ceil(margin / z), dim))
        for (a, b), z, dim in zip(rec["bbox"], zooms, shape)
    )


def _best_index(mask: np.ndarray, axis: int) -> int:
    other = tuple(i for i in range(3) if i != axis)
    return int(np.argmax(mask.sum(axis=other)))


def _view(arrays, axis: int, index: int, log_axis: int, zooms):
    """2D slices through *index* along *axis*, oriented with the log axis horizontal."""
    rem = [a for a in range(3) if a != axis]
    views = [np.take(a, index, axis=axis) for a in arrays]
    if rem[0] == log_axis:
        views = [v.T for v in views]
        rem = rem[::-1]
    zr, zc = zooms[rem[0]], zooms[rem[1]]
    rows, cols = views[0].shape
    return views, [0, cols * zc, rows * zr, 0]


def _scale_bar(ax, extent):
    x0 = extent[1] * 0.05
    y0 = extent[2] * 0.92
    ax.plot([x0, x0 + SCALE_MM], [y0, y0], color="white", lw=2.5, solid_capstyle="butt")
    ax.text(x0, y0 - extent[2] * 0.03, f"{SCALE_MM:g} mm", color="white", fontsize=8)


def render(ct: np.ndarray, consensus: np.ndarray, lab: np.ndarray, rec: dict, zooms: Sequence[float],
           log_axis: int, window: Tuple[float, float], out_path: Path) -> Path:
    """Top row: CT only. Bottom row: candidate outlined in yellow, other predicted defects in
    their class colours, the log boundary in white. Right: whole cross-section with the crop.

    Nothing about model confidence is drawn, so a reviewer is not anchored by it.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    crop = crop_slices(rec, ct.shape, zooms)
    img = ct[crop].astype(np.float32)
    comp = lab[crop] == rec["k"]
    cons = consensus[crop]
    lo, hi = window
    order = [log_axis] + [a for a in range(3) if a != log_axis]
    titles = ["A  cross-section", "B  along the log", "C  along the log"]

    fig, axs = plt.subplots(2, 4, figsize=(13, 6.4), dpi=80)
    for col, axis in enumerate(order):
        idx = _best_index(comp, axis)
        (s_img, s_comp, s_cons), extent = _view([img, comp, cons], axis, idx, log_axis, zooms)
        for row in (0, 1):
            ax = axs[row, col]
            ax.imshow(s_img, cmap="gray", vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            _scale_bar(ax, extent)
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
                continue
            inside = s_cons > 0
            if inside.any() and not inside.all():
                ax.contour(inside.astype(float), levels=[0.5], colors="white", linewidths=0.6,
                           extent=extent, origin="upper")
            for c in REVIEW_CLASSES:
                m = (s_cons == c) & ~s_comp
                if m.any():
                    color = tuple(v / 255 for v in config.CLASS_COLORS[c])
                    ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=0.8,
                               extent=extent, origin="upper")
            if s_comp.any():
                ax.contour(s_comp.astype(float), levels=[0.5], colors="yellow", linewidths=1.6,
                           extent=extent, origin="upper")

    ctx_ax = axs[0, 3]
    centre = int(np.clip(round(rec["centroid"][log_axis]), 0, ct.shape[log_axis] - 1))
    plane = [a for a in range(3) if a != log_axis]
    full = np.take(ct, centre, axis=log_axis)[::2, ::2].astype(np.float32)
    zr, zc = zooms[plane[0]] * 2, zooms[plane[1]] * 2
    ctx_ax.imshow(full, cmap="gray", vmin=lo, vmax=hi, extent=[0, full.shape[1] * zc, full.shape[0] * zr, 0])
    r0, r1 = crop[plane[0]].start * zooms[plane[0]], crop[plane[0]].stop * zooms[plane[0]]
    c0, c1 = crop[plane[1]].start * zooms[plane[1]], crop[plane[1]].stop * zooms[plane[1]]
    ctx_ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor="yellow", lw=1.5))
    ctx_ax.set_title("whole cross-section", fontsize=10)
    ctx_ax.set_xticks([])
    ctx_ax.set_yticks([])

    info = axs[1, 3]
    info.axis("off")
    r_norm = rec.get("r_norm")
    radial = f"{r_norm:.2f}" if r_norm is not None and math.isfinite(r_norm) else "–"
    info.text(0.0, 0.95, f"candidate: {rec['cls_name']}", fontsize=12, weight="bold", va="top",
              transform=info.transAxes)
    info.text(0.0, 0.78,
              f"volume  {rec['vol_mm3']:.1f} mm³\nalong log  {rec['along_log_mm']:.1f} mm\n"
              f"across  {rec['cross_mm']:.1f} mm\nradial position  {radial}\n"
              "(0 = pith, 1 = surface)",
              fontsize=10, va="top", transform=info.transAxes)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def image_name(rec: dict) -> str:
    return rec["id"].replace("|", "_") + ".png"
