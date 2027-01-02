#!/usr/bin/env python3
"""Saves a picture of one log: the CT and its labels, across the log and along it.

    python viewer/view_log.py train/log_06
    python viewer/view_log.py test/log_33_part0 --labels labels_hand --slice 200 --out hand.png

The folder is one of train/ or test/. --labels takes any label file in it (labels, labels_benchmark, labels_hand),
--slice the number of the cross-section (default: the one with the most defect voxels). Needs numpy, nibabel and
matplotlib. A whole log needs about 3 GB of memory.
"""
import argparse
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect galleries", "Ignore (partial scan)"]
COLORS = np.array([(0, 0, 0), (51, 204, 51), (242, 153, 26), (153, 51, 217), (153, 102, 51), (255, 0, 0), (0, 128, 255),
                   (128, 128, 128)]) / 255
AIR, BRIGHT = -1000, 400          # the CT values shown as black and white


def blend(ct, lab, alpha=0.5):
    """Grey CT with the labels in colour on top."""
    grey = np.clip((ct.astype(np.float32) - AIR) / (BRIGHT - AIR), 0, 1)
    rgb = np.repeat(grey[..., None], 3, axis=-1)
    on = lab > 0
    rgb[on] = (1 - alpha) * rgb[on] + alpha * COLORS[lab[on]]
    return rgb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path, help="e.g. train/log_06 or test/log_33_part0")
    ap.add_argument("--labels", default="labels", help="labels, labels_benchmark (train) or labels_hand (test)")
    ap.add_argument("--slice", type=int, help="the cross-section to show")
    ap.add_argument("--out", type=Path, help="the picture (default: <log>.png)")
    a = ap.parse_args(argv)
    image = nib.load(a.folder / "ct.nii.gz")
    ct = np.asarray(image.dataobj, np.int16)
    lab = np.asarray(nib.load(a.folder / f"{a.labels}.nii.gz").dataobj, np.uint8)
    dx, dy, dz = (float(v) for v in image.header.get_zooms()[:3])      # mm; the third axis runs along the log
    if a.slice is None:
        a.slice = int(np.argmax([np.isin(lab[:, :, k], (2, 3, 5, 6)).sum() for k in range(lab.shape[2])]))
    if not 0 <= a.slice < lab.shape[2]:
        raise SystemExit(f"--slice must lie between 0 and {lab.shape[2] - 1}")
    wood = np.argwhere(np.isin(lab[:, :, a.slice], (1, 2, 3, 4, 5, 6)))
    row = int(wood[:, 1].mean()) if len(wood) else lab.shape[1] // 2
    nx, ny, nz = lab.shape
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1, max(1.0, nz * dz / (nx * dx))]})
    across = {"extent": (0, nx * dx, ny * dy, 0), "interpolation": "nearest"}
    along = {"extent": (0, nz * dz, nx * dx, 0), "interpolation": "nearest"}
    none = np.zeros_like
    for k, (c, l) in enumerate(((ct[:, :, a.slice].T, lab[:, :, a.slice].T), (ct[:, row, :], lab[:, row, :]))):
        kw = along if k else across
        ax[0, k].imshow(blend(c, none(l)), **kw)
        ax[1, k].imshow(blend(c, l), **kw)
        for r in (0, 1):
            ax[r, k].set_xlabel("mm along the log" if k else "mm")
    ax[0, 0].set_title(f"CT, cross-section {a.slice}")
    ax[1, 0].set_title(a.labels)
    ax[0, 1].set_title("CT, a plane along the log")
    ax[1, 1].set_title(a.labels)
    for r in (0, 1):
        ax[r, 1].axvline((a.slice + 0.5) * dz, color="white", ls="--", lw=0.8)
    fig.legend(handles=[Patch(color=COLORS[i], label=NAMES[i]) for i in range(1, 8)], loc="lower center", ncol=7, frameon=False)
    fig.suptitle(str(a.folder))
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    out = a.out or Path(f"{a.folder.resolve().name}.png")
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
