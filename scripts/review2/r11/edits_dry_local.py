"""Dry run of Claude's edits on the laptop (round 11): the release's seg.nrrd + the cached CT, edits applied in file
order as the build applies them after the pins (annotation/edits.py), a record per edit with the CT percentiles and
the z range of what changed, and the result written as a seg.nrrd preview (same header) to OUT_DIR.

    CT_DIR=data/release_ct python edits_dry_local.py EDITS.json CASE LABELS.seg.nrrd OUT_DIR

Pinned voxels are not known on the laptop (no pins.json): check every edit with pins_near.py; the rebuild on the
cluster keeps them (keep=pinned) anyway.
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import nrrd
import numpy as np

from wood_seg.annotation import edits


def main(edits_path, case, lab_path, out_dir):
    L, h = nrrd.read(str(lab_path))
    L = np.asarray(L, np.uint8)
    zooms = [float(abs(h["space directions"][a][a])) for a in range(3)]
    C = np.asarray(nib.load(str(Path(os.environ["CT_DIR"]) / f"{case}_0000.nii.gz")).dataobj)
    for e in edits.load(case, Path(edits_path)):
        before = L.copy()
        rec = edits.apply_one(L, C, e, zooms)
        if rec["voxels"]:
            ch = before != L
            rec["ct_p10_50_90"] = [round(float(v)) for v in np.percentile(C[ch], [10, 50, 90])]
            zs = np.nonzero(ch.any(axis=(0, 1)))[0]
            rec["z"] = [int(zs.min()), int(zs.max())]
            rec["cm3"] = round(float(ch.sum()) * float(np.prod(zooms)) / 1e3, 3)
        del before
        print(json.dumps(rec), flush=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nrrd.write(str(out / f"{case}.seg.nrrd"), L, h)
    print("preview", out / f"{case}.seg.nrrd")


if __name__ == "__main__":
    main(*sys.argv[1:5])
