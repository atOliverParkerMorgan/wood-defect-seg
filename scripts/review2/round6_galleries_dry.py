"""Round 6 calibration: `voids.galleries` (step 5) run on a log's released labels (dry run, nothing written).

python scripts/review2/round6_galleries_dry.py CASE      (cwd: the data repo, on a compute node)
Prints one JSON line: the voxels and cm3 it would make Insect from Background and from Crack, the log's insect before,
and for the user's new Insect drawings ("2026-11-14") on Background or Crack the share now covered.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import background, volumes
from wood_seg.annotation import pins as P
from wood_seg.annotation import voids as V
from wood_seg.annotation.bark.surface import air_threshold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round5_probe import pin_voxels  # noqa: E402


def main(case):
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    lab = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
    ct = volumes.load(meta["ct"]).data
    inside = background.log_masks(ct, ax, zooms)[0]
    thr = float(air_threshold(ct))
    clear = (V.air_level(ct, inside) + thr) / 2.0
    out = np.array(lab, np.uint8, copy=True)
    st = V.galleries(out, ct, inside, zooms, clear, ax)
    vox = float(np.prod(zooms)) / 1e3
    ch = out != lab
    rec = {"case": case, **st, "bg_cm3": round(float((ch & (lab == 0)).sum()) * vox, 2),
           "crack_cm3": round(float((ch & (lab == 5)).sum()) * vox, 2),
           "insect_before_cm3": round(float((lab == 6).sum()) * vox, 2)}
    drawn = np.zeros(lab.shape, bool)
    for pin in P.load(case):
        if pin.get("release") == "2026-11-14" and P.NAMES[pin["target"]] == P.INSECT:
            v = pin_voxels(pin, zooms)
            v = v[np.all((v >= 0) & (v < lab.shape), axis=1)]
            drawn[tuple(v.T)] = True
    if drawn.any():
        near = ndi.binary_dilation(drawn, np.ones((3, 3, 1), bool))      # the drawing's line sits on the hole's edge
        want = near & ((lab == 0) | (lab == 5))
        lab_w = ndi.label(want, np.ones((3, 3, 3), bool))[0]
        hit = np.unique(lab_w[want & (out == 6)])
        rec["drawn_pieces"] = int(lab_w.max())
        rec["drawn_pieces_now_insect"] = int((hit > 0).sum())
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
