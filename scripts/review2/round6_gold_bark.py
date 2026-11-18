"""Round 6: where the hand annotators (CVAT, data/raw/labels) end the bark on the 21 gold parts, against the gold's
refined bark line (data/annotation/gold_bark/<part>/bark/layer_refined.nii.gz): per bark column of every 4th slice
(polar frame of `bark.refine`), the hand bark's bottom minus the line, in mm; per part and per gold log the median
and quartiles. The author's drawings put the bark 2.3-4.5 mm under the line on six logs (round 6).

python scripts/review2/round6_gold_bark.py PART [PART ...]      (cwd: the data repo, on a compute node)
"""
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.bark import refine as R
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import air_threshold


def main(part):
    ctv = volumes.load(Path("data/raw/images") / f"{part}_0000.nii.gz")
    ct = ctv.data
    ax = volumes.infer_log_axis(ct.shape, ctv.zooms)
    sp = [float(z) for k, z in enumerate(ctv.zooms) if k != ax]
    layer = volumes.load(Path("data/annotation/gold_bark") / part / "bark" / "layer_refined.nii.gz", np.uint8).data
    hand = volumes.load(Path("data/raw/labels") / f"{part}.nii.gz", np.uint8).data
    thr = float(air_threshold(ct))
    out = []
    for z in range(0, ct.shape[ax], 4):
        L = np.asarray(slice_of(layer, ax, z))
        got = R._polar_slice(R._slab(ct, ax, z), L, sp, thr)
        if got is None:
            continue
        c, th, rs, dep, Pi, lay, surf = got
        _, Hp = R.unwrap(np.asarray(slice_of(hand, ax, z)).astype(np.uint8), c, th, rs, sp, order=0)
        Hp = np.rint(Hp).astype(np.uint8)
        wood = lay == R.WOOD
        fw = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
        has = (lay == R.BARK).any(axis=0) & (fw > 0) & (surf >= 0)
        for j in np.flatnonzero(has):
            col = Hp[:, j] == 4
            s = int(surf[j])
            below = np.flatnonzero(col[s:s + int(25 / R.DR)])
            if not below.size:
                continue
            # the hand bark's bottom: the end of the first run of hand bark from the surface down
            run_end = below[0]
            while run_end + 1 < len(col) - s and col[s + run_end + 1]:
                run_end += 1
            out.append((dep[s + run_end] - dep[fw[j]]))
    v = np.array(out)
    if v.size:
        q = np.percentile(v, [10, 25, 50, 75, 90]).round(2)
        print(f"{part} columns {v.size} hand bottom - line (mm) p10..p90 {q.tolist()}", flush=True)
    else:
        print(f"{part} no columns", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
