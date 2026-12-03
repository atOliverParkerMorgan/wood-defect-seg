"""Round 7 dry run of `annotation.rot_zone` (DUB_36's ruling) on every log's current final labels: how much crack it
would make rot, and crops at the largest places, to see whether other logs have DUB_36's fissure networks.

python scripts/review2/round7_rot_zone_dry.py OUT_DIR CASE ...      (repo root, compute node)

Per case one JSON line (crack cm3, crack -> rot cm3, slices it fires on) and OUT_DIR/<case>.npz with ct_k, lab_k,
new_k crops (2H x 2H) around the N largest converted pieces (per slice), and pts.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import rot_zone, volumes
from wood_seg.annotation.bark.pipeline import slice_of

H, N = 60, 6


def main(out_dir, cases):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        d = Path("data/annotation/cases") / case
        meta = json.loads((d / "meta.json").read_text())
        ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
        lab = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
        sp = [z for k, z in enumerate(zooms) if k != ax]
        vox = float(np.prod(zooms)) / 1e3
        conv_n, fired, spots = 0, 0, []
        for z in range(lab.shape[ax]):
            L = np.asarray(slice_of(lab, ax, z))
            if not (L == rot_zone.CRACK).any():
                continue
            zn, long_ = rot_zone.zone(L, sp)
            conv = zn & (L == rot_zone.CRACK) & ~long_
            n = int(conv.sum())
            if not n:
                continue
            conv_n += n
            fired += 1
            cl, k = ndi.label(conv, np.ones((3, 3), bool))
            sizes = np.bincount(cl.ravel())
            for i in range(1, k + 1):
                if sizes[i] >= 40:
                    c = np.argwhere(cl == i).mean(axis=0).round().astype(int)
                    spots.append((int(sizes[i]), z, int(c[0]), int(c[1])))
        crack = int((lab == rot_zone.CRACK).sum())
        print(json.dumps({"case": case, "crack_cm3": round(crack * vox, 2), "to_rot_cm3": round(conv_n * vox, 2),
                          "share": round(conv_n / max(crack, 1), 3), "slices": fired}), flush=True)
        if not spots:
            continue
        spots.sort(reverse=True)
        pick, seen = [], []
        for s in spots:                       # the largest, at least 40 slices apart
            if all(abs(s[1] - t[1]) > 40 for t in seen):
                pick.append(s)
                seen.append(s)
            if len(pick) == N:
                break
        ct = volumes.load(meta["ct"]).data
        res = {"pts": np.array([[p[2], p[3], p[1]] for p in pick])}
        for k, (_, z, x, y) in enumerate(pick):
            L = np.asarray(slice_of(lab, ax, z))
            zn, long_ = rot_zone.zone(L, sp)
            new = L.copy()
            new[zn & (L == rot_zone.CRACK) & ~long_] = rot_zone.ROT
            for name, s in (("ct", np.asarray(slice_of(ct, ax, z))), ("lab", L), ("new", new)):
                a = np.zeros((2 * H, 2 * H), s.dtype)
                x0, y0 = x - H, y - H
                sx, sy = max(x0, 0), max(y0, 0)
                ex, ey = min(x0 + 2 * H, s.shape[0]), min(y0 + 2 * H, s.shape[1])
                a[sx - x0:ex - x0, sy - y0:ey - y0] = s[sx:ex, sy:ey]
                res[f"{name}_{k}"] = a
        np.savez_compressed(out / f"{case}.npz", **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
