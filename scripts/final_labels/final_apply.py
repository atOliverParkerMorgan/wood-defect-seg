"""Step 4, one log: back up final/ and meta.json (once), mark the crack redraw applied, rebuild the final labels
with every step (`_apply_case`), then check insect damage voxel by voxel against the backup.
python final_apply.py <index>   (from the data repo, code from master)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.cli import _apply_case
from wood_seg.annotation.crack.logs import apply_log
from wood_seg.annotation.crack.rules import CODE_INSECT

root = Path("data/annotation/cases")
case = sorted(d.name for d in root.iterdir() if (d / "meta.json").exists())[int(sys.argv[1])]
d = root / case
fin = d / "final" / f"{case}.nii.gz"
bk = Path.home() / "final_run" / "final_before"
qa = Path.home() / "final_run" / "qa"
bk.mkdir(parents=True, exist_ok=True)
qa.mkdir(parents=True, exist_ok=True)
if not (bk / f"{case}.nii.gz").exists():
    shutil.copy2(d / "meta.json", bk / f"{case}.meta.json")
    shutil.copy2(d / "final" / "provenance.json", bk / f"{case}.provenance.json")
    shutil.copy2(fin, bk / f"{case}.nii.gz.tmp")
    (bk / f"{case}.nii.gz.tmp").replace(bk / f"{case}.nii.gz")
print(apply_log(d, rebuild=False), flush=True)
_apply_case(d, [], [], 0.7)
before = volumes.load(bk / f"{case}.nii.gz", np.uint8).data
after = volumes.load(fin, np.uint8).data
code = volumes.load(d / "crack" / "codes.nii.gz", np.uint8).data
ib, ia = before == 6, after == 6
lost, added = ib & ~ia, ia & ~ib
doc = {"case": case, "insect_before": int(ib.sum()), "insect_after": int(ia.sum()), "lost": int(lost.sum()),
       "added": int(added.sum()), "added_not_crack_insect_code": int((added & (code != CODE_INSECT)).sum()),
       "lost_to": {str(c): int(n) for c, n in enumerate(np.bincount(after[lost], minlength=8)) if n},
       "before": {str(c): int(n) for c, n in enumerate(np.bincount(before.ravel(), minlength=8)) if n},
       "after": {str(c): int(n) for c, n in enumerate(np.bincount(after.ravel(), minlength=8)) if n},
       "shape_same": before.shape == after.shape}
(qa / f"{case}.insect.json").write_text(json.dumps(doc, indent=1))
print(json.dumps(doc), flush=True)
