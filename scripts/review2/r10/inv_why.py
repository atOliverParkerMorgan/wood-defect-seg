"""Why an invariant is not zero on a log (round 10, 2026-12-03): sorts the pieces invariants.py counts into causes.

  python inv_why.py LABELS.nii.gz CASE OUT.json      (cwd: the data repo; compute node)

- closed clear air labelled Healthy wood/Knot (>= 10 mm3, not touching Background): which defect classes each piece
  touches (26-neighbours), its depth under the log surface, its length along the log and width, its darkest CT.
- Insect pieces under 2 mm3: by size (< 1 mm3, 1-2 mm3), with clear air or not, within 3 mm of Bark or not, touching
  another class.
- Rot pieces under 5 mm3: the same.
- Crack pieces of at least 5 mm3 without clear air: darkest CT against air, the clear level, the threshold and wood.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import background, volumes
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.voids import air_level

S26 = np.ones((3, 3, 3), bool)
BG, WOOD, KNOT, ROT, BARK, CRACK, INSECT, IGNORE = range(8)
NAMES = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ignore"]


def small(L, C, cls, lim, vox, clear, near_bark):
    lab, n = ndi.label(L == cls, S26)
    if not n:
        return {}
    size = np.bincount(lab.ravel(), minlength=n + 1) * vox
    ids = np.flatnonzero(size < lim)
    ids = ids[ids > 0]
    has_air = np.bincount(lab[(lab > 0) & (C <= clear)], minlength=n + 1) > 0
    nb = np.bincount(lab[(lab > 0) & near_bark], minlength=n + 1) > 0
    objs = ndi.find_objects(lab)
    tch = {}
    for k in ids:
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in objs[k - 1])
        m = lab[sl] == k
        ring = ndi.binary_dilation(m, S26) & ~m
        key = "+".join(sorted({NAMES[c] for c in np.unique(L[sl][ring])} - {"wood"})) or "wood only"
        tch[key] = tch.get(key, 0) + 1
    return {"n": int(len(ids)), "under_1mm3": int((size[ids] < 1.0).sum()),
            "with_clear_air": int(has_air[ids].sum()), "near_bark": int(nb[ids].sum()),
            "touching": dict(sorted(tch.items(), key=lambda kv: -kv[1])[:8])}


def main(lab_path, case, out):
    meta = json.loads(Path(f"data/annotation/cases/{case}/meta.json").read_text())
    axis, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    vox = float(np.prod(zooms))
    L = volumes.load(lab_path, np.uint8).data
    C = np.asarray(volumes.load(meta["ct"]).data)
    thr = float(background.air_threshold(C))
    log = background.log_masks(C, axis, zooms, thr)[0]
    air = air_level(C, log)
    clear = (air + thr) / 2.0
    w = C[L == WOOD]
    wood = float(np.median(w[:: max(w.size // 1_000_000, 1)])) if w.size else thr
    del w
    res = {"case": case, "thr": thr, "air": air, "clear": clear, "wood": wood}
    sp = [z for k, z in enumerate(zooms) if k != axis]
    filled = np.zeros(L.shape, bool)
    depth = np.zeros(L.shape, np.float32)
    for z in range(L.shape[axis]):
        f = ndi.binary_fill_holes(np.asarray(slice_of(log, axis, z)))
        slice_of(filled, axis, z)[...] = f
        slice_of(depth, axis, z)[...] = ndi.distance_transform_edt(f, sampling=sp)
    r = [max(1, int(round(3.0 / z))) for z in zooms]
    near_bark = ndi.maximum_filter((L == BARK).view(np.uint8), size=[2 * k + 1 for k in r]).astype(bool)

    # closed clear air labelled tissue
    ca = (C < clear) & ((L == WOOD) | (L == KNOT)) & filled
    lab, n = ndi.label(ca, S26)
    pieces = []
    if n:
        open_ = np.bincount(lab[ndi.binary_dilation(L == BG, S26) & ca], minlength=n + 1) > 0
        size = np.bincount(lab.ravel(), minlength=n + 1) * vox
        keep = (~open_) & (size >= 10.0)
        keep[0] = False
        objs = ndi.find_objects(lab)
        for k in np.flatnonzero(keep):
            sl = objs[k - 1]
            slx = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
            m = lab[slx] == k
            ring = ndi.binary_dilation(m, S26) & ~m
            tc = {NAMES[c]: int((L[slx][ring] == c).sum()) for c in np.unique(L[slx][ring])}
            p = np.argwhere(lab[sl] == k)
            pt = (p[len(p) // 2] + [s.start for s in sl]).tolist()
            along = (sl[axis].stop - sl[axis].start) * zooms[axis]
            pieces.append({"point": pt, "mm3": round(float(size[k]), 1), "along_mm": round(along, 1),
                           "depth_mm": round(float(depth[tuple(pt)]), 1), "ct_min": float(C[sl][lab[sl] == k].min()),
                           "touch": tc})
        pieces.sort(key=lambda d: -d["mm3"])
    kinds = {}
    for p in pieces:
        t = {k for k in p["touch"] if k not in ("wood", "knot")}
        key = "+".join(sorted(t)) or "tissue only"
        kinds.setdefault(key, [0, 0.0])
        kinds[key][0] += 1
        kinds[key][1] = round(kinds[key][1] + p["mm3"] / 1e3, 3)
    res["closed_clear_air"] = {"n": len(pieces), "by_touch": kinds, "pieces": pieces[:20]}
    del lab, ca
    res["small_insect"] = small(L, C, INSECT, 2.0, vox, clear, near_bark)
    res["small_rot"] = small(L, C, ROT, 5.0, vox, clear, near_bark)

    # crack pieces without clear air
    crack = L == CRACK
    lab, n = ndi.label(crack, S26)
    if n:
        size = np.bincount(lab.ravel(), minlength=n + 1) * vox
        has_air = np.bincount(lab[crack & (C <= clear)], minlength=n + 1) > 0
        bad = np.flatnonzero((size >= 5.0) & ~has_air)
        bad = bad[bad > 0]
        mins = ndi.minimum(C, lab, bad) if len(bad) else []
        mins = np.asarray(mins, float)
        res["crack_without_air"] = {
            "n": int(len(bad)), "cm3": round(float(size[bad].sum()) / 1e3, 3),
            "ct_min_quartiles": [float(q) for q in np.percentile(mins, [0, 25, 50, 75, 100])] if len(bad) else [],
            "below_thr": int((mins <= thr).sum()), "below_mid_thr_wood": int((mins <= (thr + wood) / 2).sum())}
    Path(out).write_text(json.dumps(res, indent=1))
    print(case, json.dumps({k: res[k] for k in ("thr", "clear", "wood")}),
          json.dumps(res["closed_clear_air"]["by_touch"]), json.dumps(res["small_insect"]), json.dumps(res["small_rot"]),
          json.dumps(res.get("crack_without_air")), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
