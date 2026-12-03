"""Dry run of Claude's edits (annotation/edits.py) on one log: applied to the released labels (or LABELS=path), each
edit's record with the CT percentiles of the voxels it changes, and a preview volume to render with the review service
(`labels_dir: "../rv12/edits_preview"`).

    python edits_dry.py EDITS.json CASE [OUT_DIR]     (cwd: the data repo; on a compute node)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import edits, volumes

REL = Path("data/release/final_labels_2026-11-26/logs")


def main(edits_path, case, out_dir=None):
    out_dir = Path(out_dir or Path.home() / "rv12" / "edits_preview")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path("data/annotation/cases") / case / "meta.json").read_text())
    lab = volumes.load(os.environ.get("LABELS") or REL / f"{case}.nii.gz", np.uint8)
    ct = volumes.load(meta["ct"]).data
    ed = edits.load(case, Path(edits_path))
    out = lab.data.copy()
    for e in ed:
        before = out.copy() if out.size < 2e9 else None
        rec = edits.apply_one(out, ct, e, lab.zooms)
        if before is not None and rec["voxels"]:
            ch = before != out
            c = np.asarray(ct)[ch]
            rec["ct_p10_50_90"] = [round(float(v)) for v in np.percentile(c, [10, 50, 90])]
            zs = np.nonzero(ch.any(axis=(0, 1)))[0]
            rec["z"] = [int(zs.min()), int(zs.max())]
            rec["cm3"] = round(float(ch.sum()) * float(np.prod(lab.zooms)) / 1e3, 3)
        print(json.dumps(rec), flush=True)
    volumes.save_labels(out_dir / f"{case}.nii.gz", out, lab.affine)
    print("preview", out_dir / f"{case}.nii.gz", "wood grey", meta.get("wood"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
