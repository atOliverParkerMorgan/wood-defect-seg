"""Invariants a released log's labels should hold, from what each class physically is (round 10, 2026-12-02). Each is a
number that should be zero or small; a large one points at a rule that misses or a step that undid another.

  python invariants.py LABELS.nii.gz CASE OUT.json      (cwd: the data repo; compute node)

- insect_crack_contact: crack voxels 26-adjacent to Insect, and the crack pieces that touch Insect (the README: a
  touching pair is one object, except where the author's decisions set the class). Pieces under 5 mm3 are counted apart.
- crack_without_air: crack pieces of at least 5 mm3 with no voxel at or below the midpoint of air and the air
  threshold (a crack is an open gap; a piece with no air anywhere is tissue the models called crack).
- background_on_material: Background inside the log (its filled cross-section) on material (CT above the midpoint of
  the air threshold and healthy wood), in 26-connected pieces of at least 10 mm3: a hole in the labels.
- closed_clear_air_in_tissue: clear air (below the midpoint of air and the air threshold) labelled Healthy wood or Knot
  in pieces closed in the log (not touching Background) of at least 10 mm3: what voids.wood_air should have judged.
- bark_deep: Bark farther than 25 mm inside the log surface in its cross-section (the layer is at most a few cm).
- small_pieces: 26-connected pieces of Knot and Rot under 5 mm3 and of Insect under 2 mm3 (the speck clean-up leaves
  only pinned ones and clear-air pinholes).
Each entry: count, cm3 and up to 8 largest examples (point x, y, z and mm3).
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


def pieces(mask, vox, min_mm3=0.0, max_mm3=None, n_ex=8):
    lab, n = ndi.label(mask, S26)
    if not n:
        return {"n": 0, "cm3": 0.0, "examples": []}, lab, np.zeros(1, bool)
    size = np.bincount(lab.ravel(), minlength=n + 1) * vox
    keep = size >= min_mm3
    if max_mm3 is not None:
        keep &= size < max_mm3
    keep[0] = False
    ids = np.flatnonzero(keep)
    ex = []
    for k in ids[np.argsort(size[ids])[::-1][:n_ex]]:
        p = np.argwhere(lab == k)
        ex.append({"point": p[len(p) // 2].tolist(), "mm3": round(float(size[k]), 1)})
    return {"n": int(len(ids)), "cm3": round(float(size[ids].sum()) / 1e3, 3), "examples": ex}, lab, keep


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

    # 1. insect next to crack (a touching pair is one object unless the author decided it)
    crack = L == CRACK
    touch = crack & ndi.binary_dilation(L == INSECT, S26)
    lab, n = ndi.label(crack, S26)
    size = np.bincount(lab.ravel(), minlength=n + 1) * vox
    ids = np.unique(lab[touch]); ids = ids[ids > 0]
    big = ids[size[ids] >= 5.0]
    ex = []
    for k in big[np.argsort(size[big])[::-1][:8]]:
        p = np.argwhere(touch & (lab == k))
        ex.append({"point": p[len(p) // 2].tolist(), "mm3": round(float(size[k]), 1), "touch_vox": int(len(p))})
    res["insect_crack_contact"] = {"touch_vox": int(touch.sum()), "pieces": int(len(ids)), "pieces_5mm3": int(len(big)),
                                   "cm3_5mm3": round(float(size[big].sum()) / 1e3, 3), "examples": ex}
    # 2. crack pieces without air
    if n:
        has_air = np.bincount(lab[crack & (C <= clear)], minlength=n + 1) > 0
        bad = (size >= 5.0) & ~has_air
        bad[0] = False
        ids = np.flatnonzero(bad)
        ex = []
        for k in ids[np.argsort(size[ids])[::-1][:8]]:
            p = np.argwhere(lab == k)
            ex.append({"point": p[len(p) // 2].tolist(), "mm3": round(float(size[k]), 1),
                       "ct_min": float(C[lab == k].min())})
        res["crack_without_air"] = {"n": int(len(ids)), "cm3": round(float(size[ids].sum()) / 1e3, 3),
                                    "of_crack_cm3": round(float(crack.sum()) * vox / 1e3, 3), "examples": ex}
    del lab, touch, crack
    # 3. Background on material inside the log; 4. closed clear air labelled tissue
    filled = np.zeros(L.shape, bool)
    for z in range(L.shape[axis]):
        slice_of(filled, axis, z)[...] = ndi.binary_fill_holes(np.asarray(slice_of(log, axis, z)))
    mat = C > (thr + wood) / 2.0
    res["background_on_material"], _, _ = pieces(filled & (L == BG) & mat, vox, 10.0)
    ca = (C < clear) & ((L == WOOD) | (L == KNOT)) & filled
    lab, n = ndi.label(ca, S26)
    if n:
        open_ = np.bincount(lab[ndi.binary_dilation(L == BG, S26) & ca], minlength=n + 1) > 0
        closed = ca & ~open_[lab]
    else:
        closed = ca
    del lab
    res["closed_clear_air_in_tissue"], _, _ = pieces(closed, vox, 10.0)
    # 5. bark deep inside the log
    deep = np.zeros(L.shape, bool)
    sp = [z for k, z in enumerate(zooms) if k != axis]
    for z in range(L.shape[axis]):
        b = np.asarray(slice_of(L, axis, z)) == BARK
        if b.any():
            d = ndi.distance_transform_edt(np.asarray(slice_of(filled, axis, z)), sampling=sp)
            slice_of(deep, axis, z)[...] = b & (d > 25.0)
    res["bark_deep"], _, _ = pieces(deep, vox, 0.0)
    # 6. small pieces the clean-up should have removed
    res["small_pieces"] = {}
    for cls, name, lim in ((KNOT, "knot", 5.0), (ROT, "rot", 5.0), (INSECT, "insect", 2.0)):
        res["small_pieces"][name], _, _ = pieces(L == cls, vox, 0.0, lim, n_ex=3)
    Path(out).write_text(json.dumps(res, indent=1))
    print(case, json.dumps({k: (v.get("n", v.get("pieces_5mm3")) if isinstance(v, dict) and "examples" in v else
                                {kk: vv.get("n") for kk, vv in v.items()} if isinstance(v, dict) else v)
                            for k, v in res.items() if k not in ("case",)}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
