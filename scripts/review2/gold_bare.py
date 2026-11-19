"""Gold bark over bare wood: per ray from the log surface inward, does the gold (v8), the hand labels, and a model
trained only on the 31 logs (never on gold) put bark there?

python scripts/review2/gold_bare.py PRED_DIR CASE ...      (run from the repo root, on a compute node)

Every EVERY-th cross-section, NA rays from the centre of the log; along each ray (0.25 mm steps, inward from the
first non-Background voxel of v8, DEPTH_MM deep) the labels are sampled nearest-neighbour. A ray "has" a class
when any sample on it is that class. One JSON line per case: ray counts per (v8, hand, pred) bark pattern, the v8
bark thickness (mm) on the rays where only v8 has bark, and the CT there relative to air (0) and wood (1).
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

D = Path("data/raw")
GOLD = os.environ.get("GOLD", "labels_final_v8")   # the gold to check (a folder under data/raw, or a path)
EVERY = 8
NA = 360
DEPTH_MM = 25.0
STEP_MM = 0.25


def load(p, dt=np.uint8):
    img = nib.load(str(p))
    return np.asarray(img.dataobj, dt), tuple(float(z) for z in img.header.get_zooms()[:3])


def rays(sl, sp, c, rmax_vox):
    """Sample a 2-D slice along NA rays from c outward: array (NA, NR) nearest-neighbour, radius in mm."""
    r_mm = np.arange(0, rmax_vox * min(sp), STEP_MM)
    t = np.linspace(0, 2 * np.pi, NA, endpoint=False)
    x = c[0] + np.outer(np.cos(t), r_mm) / sp[0]
    y = c[1] + np.outer(np.sin(t), r_mm) / sp[1]
    return ndi.map_coordinates(sl, [x, y], order=0, mode="constant", cval=0), r_mm


def main(pred_dir, cases):
    from wood_seg.annotation.volumes import infer_log_axis

    nd = int(DEPTH_MM / STEP_MM)
    for case in cases:
        v8, zooms = load(D / GOLD / f"{case}.nii.gz")
        hand = load(D / "labels" / f"{case}.nii.gz")[0]
        pred = load(Path(pred_dir) / f"{case}.nii.gz")[0]
        ct = load(D / "images" / f"{case}_0000.nii.gz", np.float32)[0]
        ax = infer_log_axis(v8.shape, zooms)
        sp = [z for k, z in enumerate(zooms) if k != ax]
        mv = lambda a: np.moveaxis(a, ax, 2)  # noqa: E731
        V, Hd, P, C = mv(v8), mv(hand), mv(pred), mv(ct)
        air = float(np.median(ct[v8 == 0])) if (v8 == 0).any() else 0.0
        wood = float(np.median(ct[v8 == 1]))
        counts, thick, ctrel = {}, [], []
        for z in range(0, V.shape[2], EVERY):
            L = np.asarray(V[:, :, z])
            if not (L == 4).any():
                continue
            inside = L > 0
            c = np.argwhere(inside).mean(axis=0)
            rmax = int(np.hypot(*L.shape))
            lv, r_mm = rays(L, sp, c, rmax)
            lh = rays(np.asarray(Hd[:, :, z]), sp, c, rmax)[0]
            lp = rays(np.asarray(P[:, :, z]), sp, c, rmax)[0]
            lc = rays(np.asarray(C[:, :, z]), sp, c, rmax)[0]
            for a in range(NA):
                nz = np.flatnonzero(lv[a] > 0)
                if not len(nz) or lv[a][nz[-1]] == 7:
                    continue
                o = nz[-1]                                   # outermost non-Background sample on the ray
                s = slice(max(o - nd, 0), o + 1)
                key = "".join("1" if (x[a][s] == 4).any() else "0" for x in (lv, lh, lp))
                counts[key] = counts.get(key, 0) + 1
                if key == "100":
                    b = lv[a][s] == 4
                    thick.append(b.sum() * STEP_MM)
                    ctrel.append(float(np.median((lc[a][s][b] - air) / (wood - air))))
        pc = lambda v: [round(float(x), 2) for x in np.percentile(v, [10, 50, 90])] if len(v) else []  # noqa: E731
        n = sum(counts.values())
        print(json.dumps({"case": case, "rays": n, "v8_hand_pred": counts,
                          "only_v8_frac": round(counts.get("100", 0) / max(n, 1), 4),
                          "only_v8_thick_mm": pc(thick), "only_v8_ct_rel": pc(ctrel)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
