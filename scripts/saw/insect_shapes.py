"""Are the Insect labels galleries or cracks? (2026-11-29: on the stored logs many are drying cracks, straight or
branched; the shape test is the section's elongation or its skeleton against its thickness.) Per 3D Insect component (>= MIN_MM3): its cross-sections' shape (a
gallery is a tube: round, a few mm across, in every section; a crack is a sheet: long and thin in its sections), its
depth below the bark and its extent along the log. python insect_shapes.py OUT_DIR CASE... Writes OUT_DIR/<case>.json
with one row per component and a summary (volume and depth of gallery-like and crack-like components)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

MIN_MM3 = 20.0
CRACK_ELONG = 4.0          # a section at least this many times as long as wide, and
CRACK_LEN_MM = 8.0         # at least this long, is crack-like


CRACK_SKEL_MM = 8.0        # skeleton at least this long ...
CRACK_THICK_MM = 3.0       # ... and mean thickness (area / skeleton length) at most this: a crack, branched or not


def skeleton_shape(m2: np.ndarray, sp) -> tuple:
    """(skeleton length in mm, mean thickness = area / skeleton length) of a 2D mask: a gallery's section is a round
    hole (short skeleton), a crack's a thin line or a Y (long skeleton, thin)."""
    from skimage.morphology import skeletonize

    if m2.sum() < 3:
        return 0.0, 0.0
    sk = skeletonize(m2)
    length = max(float(sk.sum()) * float(np.mean(sp)), float(np.mean(sp)))
    return length, float(m2.sum() * sp[0] * sp[1]) / length


def section_shape(m2: np.ndarray, sp) -> tuple:
    """(length, width) in mm of a 2D mask from its second moments."""
    ys, xs = np.nonzero(m2)
    if len(ys) < 3:
        return float(len(ys)) * sp[0], sp[0]
    P = np.stack([ys * sp[0], xs * sp[1]], 1)
    ev = np.sort(np.linalg.eigvalsh(np.cov(P.T)))
    return 4 * np.sqrt(max(ev[1], 0)), max(4 * np.sqrt(max(ev[0], 0)), sp[0])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[2:]:
        lab = volumes.load(paths(c)[0], np.uint8)
        L, zooms = lab.data, lab.zooms
        axis = volumes.infer_log_axis(L.shape, zooms)
        sp = [float(z) for k, z in enumerate(zooms) if k != axis]
        ins = L == 6
        comp, n = ndi.label(ins, np.ones((3, 3, 3), bool))
        depth = knots.depth_below_bark(L, zooms, axis)
        vox = float(np.prod(zooms))
        rows = []
        for i, sl in enumerate(ndi.find_objects(comp), 1):
            m = comp[sl] == i
            v = m.sum() * vox
            if v < MIN_MM3:
                continue
            # the largest cross-section's shape (normal to the log axis)
            per = m.sum(axis=tuple(a for a in range(3) if a != axis))
            k = int(np.argmax(per))
            idx = [slice(None)] * 3
            idx[axis] = k
            length, width = section_shape(m[tuple(idx)], sp)
            skel, thick = skeleton_shape(m[tuple(idx)], sp)
            d = depth[sl][m]
            rows.append({"id": i, "volume_mm3": round(v, 1), "section_len_mm": round(length, 1),
                         "section_w_mm": round(width, 1), "along_log_mm": round(int(np.ptp(np.nonzero(per)[0]) + 1)
                                                                                * float(zooms[axis]), 1),
                         "depth_max_mm": round(float(d.max()), 1), "depth_med_mm": round(float(np.median(d)), 1),
                         "z": int(sl[axis].start + k),
                         "skeleton_mm": round(skel, 1), "thickness_mm": round(thick, 2),
                         "crack_like": bool((length >= CRACK_LEN_MM and length >= CRACK_ELONG * width) or
                                            (skel >= CRACK_SKEL_MM and thick <= CRACK_THICK_MM))})
        cr = [r for r in rows if r["crack_like"]]
        ga = [r for r in rows if not r["crack_like"]]
        summ = {"case": c, "components": len(rows),
                "crack_like": {"n": len(cr), "volume_cm3": round(sum(r["volume_mm3"] for r in cr) / 1000, 1),
                               "depth_med_mm": float(np.median([r["depth_med_mm"] for r in cr])) if cr else None},
                "gallery_like": {"n": len(ga), "volume_cm3": round(sum(r["volume_mm3"] for r in ga) / 1000, 1),
                                 "depth_med_mm": float(np.median([r["depth_med_mm"] for r in ga])) if ga else None,
                                 "depth_max_p90_mm": float(np.percentile([r["depth_max_mm"] for r in ga], 90))
                                 if ga else None}}
        (out / f"{c}.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
        if os.environ.get("SAVE_COMPONENTS"):
            import nibabel as nib
            keep = np.zeros(n + 1, np.int32)
            keep[[r["id"] for r in rows]] = [r["id"] for r in rows]
            nib.save(nib.Nifti1Image(keep[comp], lab.affine), str(Path(os.environ["SAVE_COMPONENTS"]) / f"{c}.nii.gz"))
        print(json.dumps(summ), flush=True)
