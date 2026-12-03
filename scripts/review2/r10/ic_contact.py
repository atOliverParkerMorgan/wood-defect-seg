"""Where Insect and Crack touch in a log's labels (the README: one object, unless the author decided), and why: per touching pair, the crack
piece's and the insect piece's extent along the log, how much of the contact lies within 3 mm of Bark (the seam
between bark and wood, galleries at the cambium) and how much of each piece is there. Labels only.

  python ic_contact.py LABELS.nii.gz CASE OUT.json      (cwd: the data repo)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes

S26 = np.ones((3, 3, 3), bool)
BARK, CRACK, INSECT = 4, 5, 6


def main(path, case, out):
    v = volumes.load(path, np.uint8)
    L, zooms = v.data, v.zooms
    meta = json.loads(Path(f"data/annotation/cases/{case}/meta.json").read_text())
    axis = int(meta["axis"])
    vox = float(np.prod(zooms))
    crack, insect = L == CRACK, L == INSECT
    touch_c = crack & ndi.binary_dilation(insect, S26)
    res = {"case": case, "touch_crack_vox": int(touch_c.sum()), "pairs": []}
    if touch_c.any():
        # near bark: within 3 mm (in voxels along each axis, a box) of Bark
        r = [max(1, int(round(3.0 / z))) for z in zooms]
        near_bark = ndi.maximum_filter((L == BARK).view(np.uint8), size=[2 * k + 1 for k in r]).astype(bool)
        res["touch_crack_vox_near_bark"] = int((touch_c & near_bark).sum())
        cl, _ = ndi.label(crack, S26)
        il, _ = ndi.label(insect, S26)
        touch_i = insect & ndi.binary_dilation(crack, S26)
        cids = np.unique(cl[touch_c])
        cids = cids[cids > 0]
        cobj = ndi.find_objects(cl)
        iobj = ndi.find_objects(il)
        for c in cids:
            sl = cobj[c - 1]
            m = cl[sl] == c
            # the insect pieces this crack piece touches
            grown = ndi.binary_dilation(np.pad(m, 1), S26)[1:-1, 1:-1, 1:-1]
            ins = np.unique(il[sl][grown & (il[sl] > 0)])
            ext_c = (sl[axis].stop - sl[axis].start) * zooms[axis]
            cvox = int(m.sum())
            for i in ins[ins > 0][:3]:
                isl = iobj[i - 1]
                ext_i = (isl[axis].stop - isl[axis].start) * zooms[axis]
                ivox = int((il[isl] == i).sum())
                tv = touch_c[sl] & m
                p = np.argwhere(tv)
                pt = (p[len(p) // 2] + [s.start for s in sl]).tolist() if len(p) else None
                res["pairs"].append({"crack_mm3": round(cvox * vox, 1), "crack_along_mm": round(ext_c, 1),
                                     "insect_mm3": round(ivox * vox, 1), "insect_along_mm": round(ext_i, 1),
                                     "touch_vox": int(tv.sum()),
                                     "crack_near_bark": round(float((m & near_bark[sl]).mean()), 2),
                                     "insect_near_bark": round(float(((il[isl] == i) & near_bark[isl]).mean()), 2),
                                     "point": pt})
        res["pairs"].sort(key=lambda d: -d["touch_vox"])
    Path(out).write_text(json.dumps(res, indent=1))
    print(case, res["touch_crack_vox"], res.get("touch_crack_vox_near_bark"), len(res["pairs"]), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
