"""Round 7 dry run of `annotation.seam` on released labels: seam volume per log and crops at random seam places.

python scripts/review2/round7_seam_dry.py LABELS_DIR OUT_DIR CASE ...      (repo root, compute node)

Per case one JSON line (seam cm3, the labels the seam had: all Background by construction, and how many slices carry
it) and OUT_DIR/<case>.npz with ct_k, lab_k, seam_k crops (2H x 2H) at N random seam voxels, and pts.
"""
import json
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import seam, volumes
from wood_seg.annotation.bark.pipeline import slice_of

H, N = 40, 8


def main(labels_dir, out_dir, cases):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for case in cases:
        meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
        ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
        lab = volumes.load(Path(labels_dir) / f"{case}.nii.gz", np.uint8).data
        m = seam.mask(lab, zooms, ax)
        vox = float(np.prod(zooms)) / 1e3
        pts = np.argwhere(m)
        per_slice = np.count_nonzero(m.reshape(-1, m.shape[ax]) if ax == 2 else np.moveaxis(m, ax, 2).reshape(-1, m.shape[ax]), axis=0)
        print(json.dumps({"case": case, "seam_cm3": round(float(m.sum()) * vox, 2), "vox": int(m.sum()),
                          "slices_with_seam": int((per_slice > 0).sum()), "slices": int(m.shape[ax])}), flush=True)
        if not len(pts):
            continue
        ct = volumes.load(meta["ct"]).data
        pick = pts[rng.choice(len(pts), min(N, len(pts)), replace=False)]
        res = {"pts": pick}
        for k, p in enumerate(pick):
            z = int(p[ax])
            inpl = [int(p[i]) for i in range(3) if i != ax]
            for name, vol in (("ct", ct), ("lab", lab), ("seam", m)):
                s = np.asarray(slice_of(vol, ax, z))
                a = np.zeros((2 * H, 2 * H), s.dtype)
                x0, y0 = inpl[0] - H, inpl[1] - H
                sx, sy = max(x0, 0), max(y0, 0)
                ex, ey = min(x0 + 2 * H, s.shape[0]), min(y0 + 2 * H, s.shape[1])
                a[sx - x0:ex - x0, sy - y0:ey - y0] = s[sx:ex, sy:ey]
                res[f"{name}_{k}"] = a
        np.savez_compressed(out / f"{case}.npz", **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
