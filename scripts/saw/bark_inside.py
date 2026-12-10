"""Bark labels inside the log: Bark voxels deeper than DEEP_MM under the log's closed outline (each cross-section closed
over knots.OUTLINE_CLOSE_MM and filled, so a split's faces are inside). The bark layer covers the outside; bark along
an internal crack face (DUB_18's split, 2026-11-29) is a labelling error. python bark_inside.py OUT_DIR CASE...
Writes OUT_DIR/<case>.json: the volume, the slices it spans, the CT of those voxels (air or tissue), and up to 5 slices
to look at."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

DEEP_MM = 20.0

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[2:]:
        lp, cp = paths(c)
        lab = volumes.load(lp, np.uint8)
        L, zooms = lab.data, lab.zooms
        axis = volumes.infer_log_axis(L.shape, zooms)
        # depth under the closed outline alone (depth_below_bark counts Bark as outside, so a bark voxel would be 0)
        sp = [float(z) for k, z in enumerate(zooms) if k != axis]
        it = max(1, int(round(knots.OUTLINE_CLOSE_MM / min(sp))))
        st = ndi.generate_binary_structure(2, 1)
        solid = np.zeros(L.shape, bool)
        for z in range(L.shape[axis]):
            idx = [slice(None)] * 3
            idx[axis] = z
            sl = L[tuple(idx)] > 0
            if sl.any():
                solid[tuple(idx)] = ndi.binary_fill_holes(
                    ndi.binary_closing(np.pad(sl, it), st, iterations=it)[it:-it, it:-it])
        d = ndi.distance_transform_edt(solid, sampling=zooms)
        del solid
        m = (L == 4) & (d > DEEP_MM)
        vox = float(np.prod(zooms))
        doc = {"case": c, "bark_inside_cm3": round(float(m.sum()) * vox / 1000, 2),
               "bark_cm3": round(float((L == 4).sum()) * vox / 1000, 1)}
        if m.any():
            ct = volumes.load(cp).data
            per = m.sum(axis=tuple(a for a in range(3) if a != axis))
            zs = np.nonzero(per)[0]
            doc["slices"] = [int(zs.min()), int(zs.max())]
            doc["slices_n"] = int(len(zs))
            vals = np.asarray(ct)[m]
            doc["ct_median"] = float(np.median(vals))
            doc["air_share"] = round(float((vals < -500).mean()), 3)
            top = np.argsort(per)[::-1][:5]
            doc["look_at"] = [int(z) for z in top if per[z] > 0]
        (out / f"{c}.json").write_text(json.dumps(doc))
        print(json.dumps(doc), flush=True)
