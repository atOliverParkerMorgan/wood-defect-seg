"""Insect damage of one rebuilt log against its labels before the round: lost voxels and why, added voxels and from what.
python insect_check.py <log>  -> ~/$RUN_HOME/qa/<log>.insect.json (read by qa_summary.py)
RUN_HOME (the round's directory under ~, e.g. rv13) is required: the labels before the round are ~/$RUN_HOME/final_before.
INSECT_AFTER (optional): a directory of <log>.nii.gz to check instead of the case's final labels (a released round).
"""
import json
import os, sys
from pathlib import Path
import numpy as np, nibabel as nib
case = sys.argv[1]
if not os.environ.get("RUN_HOME"):
    sys.exit("insect_check.py: set RUN_HOME (the round's directory under ~, e.g. rv13)")
H = Path.home() / os.environ["RUN_HOME"]
d = Path("data/annotation/cases") / case
before = np.asarray(nib.load(str(H / "final_before" / f"{case}.nii.gz")).dataobj, np.uint8)
after_dir = Path(os.environ["INSECT_AFTER"]) if os.environ.get("INSECT_AFTER") else d / "final"
after = np.asarray(nib.load(str(after_dir / f"{case}.nii.gz")).dataobj, np.uint8)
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
