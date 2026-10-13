"""Review images of one rot object: a cross-section and two planes along the log, CT on top and the
levels drawn below (CORE magenta, WIDE orange, SOFT yellow dashed; knot red, crack cyan thin)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wood_seg.annotation.rot.levels import CORE, SOFT, WIDE

PAD_MM, MIN_MM, PAD_Z_MM, MIN_Z_MM = 12.0, 40.0, 16.0, 50.0


def _window(dim, lo, hi, pad, minimum, zooms, shape):
    lo, hi = lo - pad / zooms[dim], hi + pad / zooms[dim]
    need = minimum / zooms[dim] - (hi - lo)
    if need > 0:
        lo, hi = lo - need / 2, hi + need / 2
    return slice(int(max(0, np.floor(lo))), int(min(shape[dim], np.ceil(hi))))


def planes(vol: np.ndarray, rec: dict, axis: int, zooms) -> dict:
    """The three views of *vol* through the object's centroid, longitudinal views with the log axis
    horizontal."""
    a, b = [d for d in range(3) if d != axis]
    bb, c = rec["bbox"], [int(round(v)) for v in rec["centroid"]]
    wa = _window(a, *bb[a], PAD_MM, MIN_MM, zooms, vol.shape)
    wb = _window(b, *bb[b], PAD_MM, MIN_MM, zooms, vol.shape)
    wz = _window(axis, *bb[axis], PAD_Z_MM, MIN_Z_MM, zooms, vol.shape)
    out = {}
    for name, fix, spans in (("ax", (axis, c[axis]), {a: wa, b: wb}), ("la", (a, c[a]), {b: wb, axis: wz}),
                             ("lb", (b, c[b]), {a: wa, axis: wz})):
        idx = [None] * 3
        idx[fix[0]] = fix[1]
        for d, s in spans.items():
            idx[d] = s
        img = np.asarray(vol[tuple(idx)])
        dims = sorted(spans)
        if name != "ax" and dims[0] == axis:
            img = img.T
        out[name] = img
    return out


def aspect(axis: int, zooms):
    a, b = [d for d in range(3) if d != axis]
    rows_ax, cols_ax = sorted((a, b))
    return {"ax": zooms[rows_ax] / zooms[cols_ax], "la": zooms[b] / zooms[axis], "lb": zooms[a] / zooms[axis]}


def object_image(ct, levels, lab, cons, rec: dict, axis: int, zooms, path: Path, title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    views = {k: planes(v, rec, axis, zooms) for k, v in
             dict(ct=ct, lv=levels, lab=lab, cons=cons).items()}
    asp = aspect(axis, zooms)
    vals = np.concatenate([views["ct"][v].ravel() for v in ("ax", "la", "lb")]).astype(np.float32)
    lo, hi = np.percentile(vals, [0.5, 99.5])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), squeeze=False)
    for j, v in enumerate(("ax", "la", "lb")):
        ctv = views["ct"][v].astype(np.float32)
        lv = np.where(views["lab"][v] == rec["k"], views["lv"][v], 0)
        for i in range(2):
            ax = axes[i][j]
            ax.imshow(ctv, cmap="gray", vmin=lo, vmax=hi, aspect=asp[v], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            px = zooms[axis] if v != "ax" else min(zooms)
            ax.plot([3, 3 + 5.0 / px], [ctv.shape[0] - 4] * 2, color="white", lw=2)
            if i == 0:
                continue
            for m, color, ls, lw in (((views["cons"][v] == 2), "red", "solid", 0.6),
                                     ((views["cons"][v] == 5), "cyan", "solid", 0.6),
                                     ((lv >= 1) & (lv <= SOFT), "yellow", "dashed", 1.0),
                                     ((lv >= 1) & (lv <= WIDE), "orange", "solid", 1.4),
                                     (lv == CORE, "magenta", "solid", 1.4)):
                if m.any() and not m.all():
                    ax.contour(m.astype(float), levels=[0.5], colors=[color], linestyles=ls, linewidths=lw)
        axes[0][j].set_title({"ax": "cross-section", "la": "along the log", "lb": "along the log"}[v], fontsize=9)
    vol = rec["vol_mm3"]
    fig.suptitle(f"{title or rec['id']}   core {vol['core']:.0f}  wide {vol['wide']:.0f}"
                 + (f"  soft {vol['soft']:.0f}" if "soft" in vol else "") + " mm³   (5 mm bar)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=70)
    plt.close(fig)
    return path
