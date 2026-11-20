"""Round 4 (2026-11-12): rebuild one log's final labels (`_apply_case`: every step, crack mouths, pins last), then diff
against the 2026-10-29 state backed up in ~/rv6/final_before. python rv6_apply.py CASE (cwd: the data repo)."""
import json
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.cli import _apply_case

case = sys.argv[1]
d = Path("data/annotation/cases") / case
fin = d / "final" / f"{case}.nii.gz"
bk, qa = Path.home() / "rv6" / "final_before", Path.home() / "rv6" / "qa"
qa.mkdir(parents=True, exist_ok=True)
assert (bk / f"{case}.nii.gz").exists(), f"no backup of {case}"
_apply_case(d, [], [], 0.7)
before = volumes.load(bk / f"{case}.nii.gz", np.uint8)
after = volumes.load(fin, np.uint8)
a, b = before.data, after.data
vox = float(np.prod(before.zooms)) / 1e3
ch = a != b
pairs, cnt = np.unique(np.stack([a[ch], b[ch]]), axis=1, return_counts=True) if ch.any() else (np.zeros((2, 0), int), [])
bgdoc = json.loads((d / "background.json").read_text())
doc = {"case": case, "shape_same": a.shape == b.shape, "changed_cm3": round(float(ch.sum()) * vox, 3),
       "changes_cm3": {f"{x}->{y}": round(int(n) * vox, 3) for x, y, n in zip(pairs[0], pairs[1], cnt)},
       "before_cm3": {str(c): round(int(n) * vox, 3) for c, n in enumerate(np.bincount(a.ravel(), minlength=8)) if n},
       "after_cm3": {str(c): round(int(n) * vox, 3) for c, n in enumerate(np.bincount(b.ravel(), minlength=8)) if n},
       "insect_lost_vox": int(((a == 6) & (b != 6)).sum()),
       "label7_same": bool(((a == 7) == (b == 7)).all()),
       "crack_mouth_vox": bgdoc.get("stats", {}).get("crack_mouth"),
       "knot_applied": (d / "knot" / "applied.json").exists()}
(qa / f"{case}.diff.json").write_text(json.dumps(doc, indent=1))
print(json.dumps({k: doc[k] for k in ("case", "changed_cm3", "changes_cm3", "crack_mouth_vox", "insect_lost_vox", "label7_same")}), flush=True)
