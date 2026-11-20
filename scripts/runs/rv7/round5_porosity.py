"""Round 5 calibration (measure only): is a crack label in decayed, porous tissue (the user's rot drawings over crack on
DUB_36) different from a crack in sound wood? Per crack voxel: the share of partial-density tissue (darkness between
LO and HI, not crack, not air) in a cube of side 2r+1 voxels around it, the share of crack there, and the darkness of
the tissue around it (CT, 0 = sound wood, 1 = air). Groups: crack voxels under the user's Rot drawings, under their
Crack drawings, within 2 mm of Rot, and all.

python scripts/review2/round5_porosity.py CASE [CASE ...]   (cwd: the data repo, compute node)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from round5_probe import pin_voxels  # noqa: E402

from wood_seg.annotation import background, volumes, voids  # noqa: E402
from wood_seg.annotation import pins as P  # noqa: E402

LO, HI = 0.25, 0.75


def q(a):
    return "n=%d p10/50/90 %s" % (a.size, "/".join(f"{x:.2f}" for x in np.percentile(a, (10, 50, 90)))) if a.size else "n=0"


def main():
    for case in sys.argv[1:]:
        d = Path("data/annotation/cases") / case
        meta = json.loads((d / "meta.json").read_text())
        zooms = [float(z) for z in meta["zooms"]]
        lab = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
        crack = lab == P.CRACK
        if not crack.any():
            continue
        ct = volumes.load(meta["ct"]).data
        log = background.log_masks(ct, 2, zooms)[0]
        air = voids.air_level(ct, log)
        w = np.asarray(ct)[lab == P.WOOD]
        wood = float(np.median(w[:: max(w.size // 1_000_000, 1)]))
        del w
        idx = np.argwhere(crack)
        lo, hi = idx.min(0), idx.max(0) + 1
        pad = 8
        o = tuple(slice(max(a - pad, 0), min(b + pad, s)) for a, b, s in zip(lo, hi, lab.shape))
        L, C = lab[o], np.asarray(ct[o], np.float32)
        dark = (wood - C) / max(wood - air, 1.0)
        tissue = (L != P.CRACK) & (L != P.BACKGROUND) & (L != 7)
        partial = tissue & (dark >= LO) & (dark <= HI)
        res = {}
        for r_mm in (1.5, 3.0):
            size = [max(int(round(r_mm / z)), 1) * 2 + 1 for z in zooms]
            nt = ndi.uniform_filter(tissue.astype(np.float32), size)
            res[r_mm] = (ndi.uniform_filter(partial.astype(np.float32), size) / np.maximum(nt, 1e-3),
                         ndi.uniform_filter((L == P.CRACK).astype(np.float32), size),
                         ndi.uniform_filter(np.where(tissue, dark, 0).astype(np.float32), size) / np.maximum(nt, 1e-3))
        drot = ndi.distance_transform_edt(L != P.ROT, sampling=zooms) if (L == P.ROT).any() else np.full(L.shape, 99.0)
        cr = L == P.CRACK
        groups = {"all": cr, "near_rot_2mm": cr & (drot <= 2.0)}
        for tgt, key in ((P.ROT, "under_rot_pins"), (P.CRACK, "under_crack_pins"), (P.WOOD, "under_wood_pins")):
            m = np.zeros(L.shape, bool)
            for pin in P.load(case):
                if P.NAMES[pin["target"]] != tgt:
                    continue
                v = pin_voxels(pin, zooms) - [s.start for s in o]
                v = v[np.all((v >= 0) & (v < L.shape), axis=1)]
                m[tuple(v.T)] = True
            m = ndi.binary_dilation(m, np.ones((3, 3, 1), bool))
            groups[key] = cr & m
        print(f"=== {case} air {air:.0f} wood {wood:.0f}", flush=True)
        for g, m in groups.items():
            for r_mm, (por, cfr, dk) in res.items():
                print(f"  {g:17s} r{r_mm}: porous {q(por[m])} | crack share {q(cfr[m])} | tissue dark {q(dk[m])}",
                      flush=True)


if __name__ == "__main__":
    main()
