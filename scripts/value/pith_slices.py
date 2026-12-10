"""Whole cross-sections with the voted (cyan) and refined (yellow) pith, for logs that fail the pith check.

    python pith_slices.py OUT_DIR PITH_DIR CASE [N]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402
from wood_seg.annotation.common import pyplot  # noqa: E402


def main(out: Path, pdir: Path, case: str, n: int = 12):
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    ct = volumes.load(cp).data
    axis = volumes.infer_log_axis(lab.data.shape, lab.zooms)
    P = np.load(pdir / f"{case}_pith.npz")
    nz = lab.data.shape[axis]
    zs = np.linspace(0.05 * nz, 0.95 * nz, n).astype(int)
    plt = pyplot()
    fig, ax = plt.subplots(2, n // 2, figsize=(4 * n // 2, 8.5))
    for a, z in zip(ax.ravel(), zs):
        a.imshow(np.asarray(slice_of(ct, axis, z)), cmap="gray", vmin=-1000, vmax=500)
        L = np.asarray(slice_of(lab.data, axis, z))
        a.contour((np.isin(L, (1, 2, 3))).astype(float), [0.5], colors="g", linewidths=0.5)
        for key, col in (("voted", "c+"), ("line", "yo")):
            a.plot(P[key][z, 1], P[key][z, 0], col, ms=12, mew=2, mfc="none")
        a.set_title(f"{case} z={z}")
        a.axis("off")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{case}_slices.png", dpi=50)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 12)
