"""Whole cross-sections of a log for a manual review: CT, the released labels and the models' consensus.

python scripts/review2/overview_slices.py LABELS_DIR OUT_DIR CASE[:F1,F2,...] ...   (repo root, compute node)

Per case OUT_DIR/<case>.npz with ct_<z>, lab_<z>, cons_<z> (every voxel, float16 CT) at the given fractions of the
log's length (default 0.2, 0.4, 0.6, 0.8).
"""
import json
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.bark.pipeline import slice_of


def main(labels_dir, out_dir, specs):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        case, _, fr = spec.partition(":")
        fracs = [float(f) for f in fr.split(",")] if fr else [0.2, 0.4, 0.6, 0.8]
        d = Path("data/annotation/cases") / case
        meta = json.loads((d / "meta.json").read_text())
        ax = int(meta["axis"])
        ct = volumes.load(meta["ct"]).data
        lab = volumes.load(Path(labels_dir) / f"{case}.nii.gz", np.uint8).data
        cons = volumes.load(d / "consensus.nii.gz", np.uint8).data if (d / "consensus.nii.gz").exists() else None
        inside = np.flatnonzero([(np.asarray(slice_of(lab, ax, z)) != 7).any() for z in range(lab.shape[ax])])
        res = {}
        for f in fracs:
            z = int(inside[0] + f * (inside[-1] - inside[0]))
            res[f"ct_{z}"] = np.asarray(slice_of(ct, ax, z)).astype(np.float16)
            res[f"lab_{z}"] = np.asarray(slice_of(lab, ax, z))
            if cons is not None:
                res[f"cons_{z}"] = np.asarray(slice_of(cons, ax, z))
        np.savez_compressed(out / f"{case}.npz", **res)
        print(case, sorted(int(k[3:]) for k in res if k.startswith("ct_")), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
