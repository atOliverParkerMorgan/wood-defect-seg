"""Images of the bark boundaries: the QA sheet per log."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from wood_seg.annotation.bark.pipeline import CANDIDATES, BarkResult, slice_of

COLORS = {"A": "red", "B": "cyan", "C": "yellow"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def boundary_line(result: BarkResult, i: int, depth: np.ndarray) -> np.ndarray:
    """Closed polyline (row, col voxel coordinates) of a boundary on slice i."""
    part = result.part(i)
    sp = np.array([s for k, s in enumerate(result.spacing) if k != result.axis])
    pts = result.outline[part] + depth[part, None] * result.normal[part] / sp
    return np.vstack([pts, pts[:1]])


def qa_image(ct: np.ndarray, result: BarkResult, out_path: Path, case: str, window: Sequence[float]) -> Path:
    """Six slices along the log, each in full and zoomed where the candidates disagree most."""
    plt = _plt()
    n = len(result.slices)
    picks = sorted(set(np.linspace(0, n - 1, min(6, n)).round().astype(int).tolist())) if n else []
    fig, axes = plt.subplots(4, 3, figsize=(15, 20), dpi=70)
    lo, hi = window
    sp = np.array([s for k, s in enumerate(result.spacing) if k != result.axis])
    for j, ax in enumerate(axes.ravel()):
        ax.axis("off")
        k = j // 6 * 3 + j % 3                      # rows 0/2: full slices, rows 1/3: their zooms
        if k >= len(picks):
            continue
        i = picks[k]
        z = int(result.slices[i])
        sl = slice_of(ct, result.axis, z)
        ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        for c in reversed(CANDIDATES):              # A, the default, on top
            line = boundary_line(result, i, result.depth[c])
            ax.plot(line[:, 1], line[:, 0], color=COLORS[c], lw=0.8, label=c)
        outline = np.vstack([result.outline[result.part(i)], result.outline[result.part(i)][:1]])
        ax.plot(outline[:, 1], outline[:, 0], color="white", lw=0.4)
        part = result.part(i)
        if (j // 3) % 2 == 0:
            ax.set_title(f"slice {z}", fontsize=9)
            if j == 0:
                ax.legend(loc="lower left", fontsize=7)
        else:
            spread = np.ptp(np.stack([result.depth[c][part] for c in CANDIDATES]), axis=0)
            centre = result.outline[part][int(np.argmax(spread))]
            half = 25.0 / sp
            ax.set_xlim(centre[1] - half[1], centre[1] + half[1])
            ax.set_ylim(centre[0] + half[0], centre[0] - half[0])
            ax.set_title(f"slice {z}, 50 mm zoom (largest disagreement)", fontsize=9)
    fig.suptitle(f"{case}: bark boundary candidates (white = outer surface; red A, cyan B, yellow C)", fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
