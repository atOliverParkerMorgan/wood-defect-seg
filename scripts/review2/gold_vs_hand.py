"""Where the gold (labels_final_v8) departs from the hand labels, and what a model trained only on the 31 logs says there.

python scripts/review2/gold_vs_hand.py PRED_DIR CASE...      (run from the repo root, on a compute node)

Per gold part, one JSON line:
- hand_<cls>_in_v8 / v8_<cls>_in_hand: the other label set's classes on the voxels of bark (4) and crack (5);
- pred_<cls>_in_v8: the model's bark and crack against v8 (tp, fp, fn);
- hand_crack_dropped: hand crack voxels that v8 does not call crack: their v8 classes, depth below the log surface
  (mm, p10/p50/p90, distance to the nearest Background voxel of v8), their CT relative to air (0) and wood (1), and
  how many of them the model calls crack;
- crack_by_version: crack voxels per earlier gold version (labels_crack_v2, labels_final .. v8), to see when they left;
- outer_bark: hand bark voxels that v8 calls Background (outside the log) or wood, and their depth.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

D = Path("data/raw")
NAMES = {0: "bg", 1: "wood", 2: "knot", 3: "rot", 4: "bark", 5: "crack", 6: "insect", 7: "ign"}
VERSIONS = ["labels_crack_v2", "labels_final", "labels_final_v2", "labels_final_v3", "labels_final_v4",
            "labels_final_v5", "labels_final_v6", "labels_final_v7", "labels_final_v8"]


def load(p, dt=np.uint8):
    img = nib.load(str(p))
    return np.asarray(img.dataobj, dt), tuple(float(z) for z in img.header.get_zooms()[:3])


def hist(v):
    return {NAMES[k]: int(n) for k, n in enumerate(np.bincount(v.ravel(), minlength=8)) if n}


def pct(v):
    return [round(float(x), 2) for x in np.percentile(v, [10, 50, 90])] if v.size else []


def main(pred_dir, cases):
    for c in cases:
        hand, zooms = load(D / "labels" / f"{c}.nii.gz")
        v8, _ = load(D / "labels_final_v8" / f"{c}.nii.gz")
        pred, _ = load(Path(pred_dir) / f"{c}.nii.gz")
        ct, _ = load(D / "images" / f"{c}_0000.nii.gz", np.float32)
        out = {"case": c}
        for k in (4, 5):
            n = NAMES[k]
            out[f"hand_{n}_in_v8"] = hist(v8[hand == k])
            out[f"v8_{n}_in_hand"] = hist(hand[v8 == k])
            p, g = pred == k, v8 == k
            out[f"pred_{n}_in_v8"] = [int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())]
        air = float(np.median(ct[v8 == 0])) if (v8 == 0).any() else float("nan")
        wood = float(np.median(ct[v8 == 1]))
        rel = lambda m: pct((ct[m] - air) / (wood - air)) if m.any() else []  # noqa: E731
        depth = ndi.distance_transform_edt(v8 != 0, sampling=zooms)
        drop = (hand == 5) & (v8 != 5)
        out["hand_crack_dropped"] = {"vox": int(drop.sum()), "v8": hist(v8[drop]), "depth_mm": pct(depth[drop]),
                                     "ct_rel": rel(drop), "pred_crack": int((drop & (pred == 5)).sum()),
                                     "ct_rel_kept_crack": rel((hand == 5) & (v8 == 5))}
        ob = (hand == 4) & (v8 != 4)
        out["outer_bark"] = {"vox": int(ob.sum()), "v8": hist(v8[ob]), "depth_mm": pct(depth[ob]), "ct_rel": rel(ob),
                             "pred": hist(pred[ob])}
        cv = {}
        for v in VERSIONS:
            f = D / v / f"{c}.nii.gz"
            if f.exists():
                cv[v] = int((load(f)[0] == 5).sum())
        out["crack_by_version"] = cv
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
