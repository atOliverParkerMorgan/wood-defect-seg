"""Where a rebuilt log changed against the release of 2026-11-26, per kind of change (before class -> after class): the
voxels, the slice with the most of them and the centre of that slice's changed voxels, for the page's before/after
crops of Claude's changes (scripts/review2/build.py --changes).

    python change_spots.py OUT.json CASE [CASE ...]      (cwd: the data repo; compute node)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes

REL = Path(os.environ.get("REL", "data/release/final_labels_2026-11-26/logs"))


def main(out, cases):
    res = {}
    for case in cases:
        d = Path("data/annotation/cases") / case
        a = volumes.load(REL / f"{case}.nii.gz", np.uint8)
        b = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
        vox = float(np.prod(a.zooms)) / 1e3
        A = a.data
        ch = A != b
        kinds = []
        if ch.any():
            pairs, cnt = np.unique(np.stack([A[ch], b[ch]]), axis=1, return_counts=True)
            for (x, y), n in sorted(zip(pairs.T.tolist(), cnt.tolist()), key=lambda t: -t[1]):
                m = ch & (A == x) & (b == y)
                per = m.sum(axis=(0, 1))
                z = int(per.argmax())
                lab, k = ndi.label(m[:, :, z], np.ones((3, 3), bool))
                big = np.bincount(lab.ravel())[1:].argmax() + 1 if k else 0
                pts = np.argwhere(lab == big) if k else np.argwhere(m[:, :, z])
                c = pts[np.argmin(((pts - pts.mean(0)) ** 2).sum(1))]      # on the piece (an arc's centroid is not)
                zs = np.flatnonzero(per)
                kinds.append({"from": int(x), "to": int(y), "cm3": round(n * vox, 3), "z": z,
                              "xy": [int(round(v)) for v in c], "z_range": [int(zs.min()), int(zs.max())],
                              "slices": int(zs.size)})
        res[case] = kinds
        print(case, json.dumps(kinds[:6]), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
