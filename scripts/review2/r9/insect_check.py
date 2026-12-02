"""Insect damage of one rebuilt log against the 2026-10-26 labels: lost voxels and why, added voxels and from what.
python insect_check.py <log>  -> ~/review_fix/qa/<log>.insect.json (read by qa_summary.py)"""
import json
import os, sys
from pathlib import Path
import numpy as np, nibabel as nib
case = sys.argv[1]
H = Path.home() / os.environ.get("RUN_HOME", "rv12")
d = Path("data/annotation/cases") / case
before = np.asarray(nib.load(str(H / "final_before" / f"{case}.nii.gz")).dataobj, np.uint8)
after = np.asarray(nib.load(str(d / "final" / f"{case}.nii.gz")).dataobj, np.uint8)
code = np.asarray(nib.load(str(d / "crack" / "codes.nii.gz")).dataobj, np.uint8)
ib, ia = before == 6, after == 6
lost, added = ib & ~ia, ia & ~ib
fixed = lost & (after == 5) & (code != 2)          # the insect slabs the old transverse rule cut out of cracks
doc = {"case": case, "insect_before": int(ib.sum()), "insect_after": int(ia.sum()),
       "lost_total": int(lost.sum()), "lost_to_crack_fix": int(fixed.sum()), "lost": int((lost & ~fixed).sum()),
       "lost_to": {str(c): int(n) for c, n in enumerate(np.bincount(after[lost], minlength=8)) if n},
       "added": int(added.sum()), "added_from": {str(c): int(n) for c, n in enumerate(np.bincount(before[added], minlength=8)) if n},
       "added_not_explained": int((added & (before != 0) & (code != 2)).sum())}
(H / "qa" / f"{case}.insect.json").write_text(json.dumps(doc, indent=1))
print(json.dumps(doc), flush=True)
