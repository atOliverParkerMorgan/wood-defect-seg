"""Gridded section crops for tracing area edits (round 11, laptop).

    CT_DIR=data/release_ct python frames.py LABELS.seg.nrrd CASE X0 X1 Y0 Y1 Z1,Z2,... OUT.png

One row per slice z: the CT and the CT with the labels' outlines (knot orange, rot purple, crack red, insect blue,
bark brown), x down and y across as on the pin page, ticks every 5 voxels, a grid every 10. Prints the CT percentiles
of the labelled knot and of the wood in the box, for choosing an edit's CT window.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import nrrd  # noqa: E402
import numpy as np  # noqa: E402

COL = {2: "orange", 3: "magenta", 4: "saddlebrown", 5: "red", 6: "deepskyblue", 0: "yellow"}


def main(lab_path, case, x0, x1, y0, y1, zs, out):
    x0, x1, y0, y1 = int(x0), int(x1), int(y0), int(y1)
    zs = [int(z) for z in zs.split(",")]
    L, _ = nrrd.read(str(lab_path))
    C = np.asarray(nib.load(str(Path(os.environ["CT_DIR"]) / f"{case}_0000.nii.gz")).dataobj)
    lab = np.stack([np.asarray(L[x0:x1 + 1, y0:y1 + 1, z]) for z in zs])
    ct = np.stack([np.asarray(C[x0:x1 + 1, y0:y1 + 1, z], np.float32) for z in zs])
    del L, C
    for k, nm in ((2, "knot"), (1, "wood")):
        v = ct[lab == k]
        if v.size:
            print(nm, "p5/25/50/75/95", [round(float(q)) for q in np.percentile(v, [5, 25, 50, 75, 95])])
    lo, hi = np.percentile(ct, [1, 99.5])
    n = len(zs)
    w = (y1 - y0 + 1) / 25
    h = (x1 - x0 + 1) / 25
    fig, axs = plt.subplots(n, 2, figsize=(2 * w + 1, n * h + 0.6 * n), squeeze=False)
    for i, z in enumerate(zs):
        for j in range(2):
            a = axs[i][j]
            a.imshow(ct[i], cmap="gray", vmin=lo, vmax=hi, extent=(y0 - .5, y1 + .5, x1 + .5, x0 - .5),
                     interpolation="nearest")
            if j:
                for k, c in COL.items():
                    m = lab[i] == k
                    if m.any():
                        a.contour(np.arange(y0, y1 + 1), np.arange(x0, x1 + 1), m.astype(float), [0.5], colors=c,
                                  linewidths=0.8)
            a.set_xticks(range((y0 // 5) * 5, y1 + 1, 5), minor=True)
            a.set_yticks(range((x0 // 5) * 5, x1 + 1, 5), minor=True)
            a.set_xticks(range((y0 // 10) * 10, y1 + 1, 10))
            a.set_yticks(range((x0 // 10) * 10, x1 + 1, 10))
            a.tick_params(labelsize=6)
            a.grid(True, which="major", color="cyan", alpha=0.25, linewidth=0.4)
            a.set_title(f"{case} z{z} (x down, y across)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:9])
