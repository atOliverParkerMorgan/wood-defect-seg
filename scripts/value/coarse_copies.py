"""10a: coarse copies at industrial scanner grids and a "what survives" table (docs/specs/VALUE_7_12.md, item 10). Run
from the data repo, in a job.

    python coarse_copies.py OUT_DIR CASE...

Grids (in-plane, in-plane, along the log, mm): ctlog 1 x 1 x 10 (MiCROTEC CT Log), treetrace 1.1 x 1.1 x 5.
Per case and grid, OUT_DIR/<grid>/:
  <case>_ct.nii.gz      CT averaged over each target voxel (a box filter of the target size, then sampled at the
                        target centres), int16, no noise (noise for 10b is added on the fly: the CT Log's noise for oak
                        is unpublished)
  <case>_frac.nii.gz    class fractions 0-255 per target voxel, 8 channels (0 background .. 7 ignore), uint8
  <case>_labels.nii.gz  hard label: the largest fraction, ties to the priority insect > crack > rot > bark > knot > wood
  <case>.json           per class: volume kept by the hard label, objects (26-connected components; knots: the
                        instances of KNOT_DIR) keeping at least one coarse voxel of their class, and for knots of 10 mm
                        and more the coarse/fine volume ratio round each knot
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sapwood_feasibility import _release, paths  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402

GRIDS = {"ctlog": (1.0, 1.0, 10.0), "treetrace": (1.1, 1.1, 5.0)}
PRIORITY = [6, 5, 3, 4, 2, 1, 7, 0]          # ties go to the first
KDIR = Path(os.environ.get("KNOT_DIR", "data/derived/knots/2026-11-26"))
MIN_OBJ_MM3 = 5.0
NAMES = {1: "wood", 2: "knot", 3: "rot", 4: "bark", 5: "crack", 6: "insect"}


def target(shape, zooms, axis, grid):
    """Target spacing per array axis, the box size in source voxels and the sample centres (in source voxel units)."""
    g = [grid[0], grid[1]]
    tz = []
    k = 0
    for a in range(3):
        if a == axis:
            tz.append(grid[2])
        else:
            tz.append(g[k])
            k += 1
    box = [max(1, int(round(t / z))) for t, z in zip(tz, zooms)]
    centres = [np.arange((t / z) / 2 - 0.5, s - 0.5, t / z) for t, z, s in zip(tz, zooms, shape)]
    return tz, box, centres


def sample(vol: np.ndarray, centres) -> np.ndarray:
    grid = np.meshgrid(*centres, indexing="ij")
    return ndi.map_coordinates(vol, grid, order=1, mode="nearest")


def one(case: str, out: Path) -> dict:
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    L, zooms = lab.data, lab.zooms
    ct = volumes.load(cp).data
    axis = volumes.infer_log_axis(L.shape, zooms)
    fine_vox = float(np.prod(zooms))
    rows = list(csv.DictReader(open(KDIR / f"{case}.csv"))) if (KDIR / f"{case}.csv").exists() else []
    inst = volumes.load(KDIR / f"{case}.nii.gz").data if rows else None
    doc = {"case": case, "release": str(_release()), "grids": {}}
    for name, grid in GRIDS.items():
        tz, box, centres = target(L.shape, zooms, axis, grid)
        coarse_vox = float(np.prod(tz))
        aff = np.array(lab.affine, float)
        for a in range(3):
            aff[:3, a] *= tz[a] / zooms[a]
        od = out / name
        od.mkdir(parents=True, exist_ok=True)
        cts = sample(ndi.uniform_filter(np.asarray(ct, np.float32), box), centres)
        nib.save(nib.Nifti1Image(np.round(cts).astype(np.int16), aff), str(od / f"{case}_ct.nii.gz"))
        del cts
        fr = np.stack([np.clip(np.round(255 * sample(ndi.uniform_filter((L == c).astype(np.float32), box), centres)),
                               0, 255).astype(np.uint8) for c in range(8)], axis=-1)
        nib.save(nib.Nifti1Image(fr, aff), str(od / f"{case}_frac.nii.gz"))
        # hard label: the largest fraction, ties to PRIORITY
        order = np.array(PRIORITY)
        best = np.argmax(fr[..., order], axis=-1)              # argmax returns the first maximum: the priority wins
        H = order[best].astype(np.uint8)
        nib.save(nib.Nifti1Image(H, aff), str(od / f"{case}_labels.nii.gz"))
        # upsample the hard label to the fine grid (nearest) to test what each fine object keeps
        idx = [np.clip(np.round((np.arange(s) - c[0]) / (c[1] - c[0])).astype(int), 0, len(c) - 1)
               if len(c) > 1 else np.zeros(s, int) for s, c in zip(L.shape, centres)]
        Hf = H[np.ix_(*idx)]
        cls = {}
        for c, cname in NAMES.items():
            fine = L == c
            nf = int(fine.sum())
            if nf == 0:
                continue
            kept_vol = float((H == c).sum()) * coarse_vox / (nf * fine_vox)
            if c == 2 and inst is not None:
                comp, n = inst, int(inst.max())
            else:
                comp, n = ndi.label(fine, np.ones((3, 3, 3), bool))
            sizes = np.bincount(comp.ravel(), minlength=n + 1)[1:] * fine_vox
            hit = np.bincount(comp[(Hf == c) & (comp > 0)].ravel(), minlength=n + 1)[1:]
            big = sizes >= MIN_OBJ_MM3
            cls[cname] = {"volume_kept": round(kept_vol, 3), "objects": int(big.sum()),
                          "objects_kept": int(((hit > 0) & big).sum()),
                          "objects_kept_share": round(float(((hit > 0) & big).sum() / max(big.sum(), 1)), 3)}
            if c == 2 and inst is not None:
                # knots of 10 mm and more: coarse knot volume round each knot (dilated 3 mm) / its fine volume
                ratios = []
                big_ids = [int(r["knot"]) for r in rows if r["kind"] == "knot" and float(r["d_max_mm"]) >= 10]
                objs = ndi.find_objects(inst)
                pad = [int(np.ceil(3.0 / z)) for z in zooms]
                for k in big_ids:
                    sl = objs[k - 1]
                    if sl is None:
                        continue
                    bx = tuple(slice(max(s.start - p, 0), s.stop + p) for s, p in zip(sl, pad))
                    m = inst[bx] == k
                    near = ndi.binary_dilation(m, iterations=3)
                    ratios.append(float(((Hf[bx] == 2) & near).sum()) / max(int(m.sum()), 1))
                cls[cname]["knots_ge10"] = len(ratios)
                cls[cname]["knots_ge10_kept"] = int(sum(r > 0 for r in ratios))
                cls[cname]["knot_volume_ratio_median"] = round(float(np.median(ratios)), 3) if ratios else None
            del comp
        doc["grids"][name] = {"spacing_mm": tz, "classes": cls}
        del fr, H, Hf
        print(case, name, json.dumps(cls), flush=True)
    (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
    return doc


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
