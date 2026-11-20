"""One log: back up final/ and meta.json (once), rebuild the final labels with the review-2 code (`_apply_case`:
every step, now with the void step and the rulings), then diff against the backup.
python rv_apply.py <index>   (cwd: the data repo; code: PYTHONPATH=~/wood-defect-seg-review/src)
-> ~/review_fix/qa/<case>.diff.json"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.cli import _apply_case

root = Path("data/annotation/cases")
case = sorted(d.name for d in root.iterdir() if (d / "meta.json").exists())[int(sys.argv[1])]
d = root / case
fin = d / "final" / f"{case}.nii.gz"
home = Path.home() / "rv4"
bk, qa = home / "final_before", home / "qa"
bk.mkdir(parents=True, exist_ok=True)
qa.mkdir(parents=True, exist_ok=True)
if not (bk / f"{case}.nii.gz").exists():
    for name in ("meta.json", "background.json"):
        if (d / name).exists():
            shutil.copy2(d / name, bk / f"{case}.{name}")
    shutil.copy2(d / "final" / "provenance.json", bk / f"{case}.provenance.json")
    if (d / "knot" / "applied.json").exists():
        shutil.copy2(d / "knot" / "applied.json", bk / f"{case}.knot_applied.json")
    for name in ("layer_refined.nii.gz", "refine.json"):           # the round-2 refined bark layer
        # rv4_log.sh backs these up BEFORE bark-refine; copying here (after it) overwrote that backup on 2026-10-29
        if (d / "bark" / name).exists() and not (bk / f"{case}.bark.{name}").exists():
            shutil.copy2(d / "bark" / name, bk / f"{case}.bark.{name}")
    shutil.copy2(fin, bk / f"{case}.nii.gz.tmp")
    (bk / f"{case}.nii.gz.tmp").replace(bk / f"{case}.nii.gz")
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
       "voids": {k: v for k, v in bgdoc.get("stats", {}).get("voids", {}).items() if k != "big"},
       "voids_big": bgdoc.get("stats", {}).get("voids", {}).get("big", []),
       "knot_applied": (d / "knot" / "applied.json").exists()}
(qa / f"{case}.diff.json").write_text(json.dumps(doc, indent=1))
print(json.dumps({k: doc[k] for k in ("case", "changed_cm3", "changes_cm3", "insect_lost_vox", "label7_same", "knot_applied")}), flush=True)
