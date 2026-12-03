"""Round 10 (2026-12-02): rebuild one log's final labels (`_apply_case`: every step, pins last), then diff against the
release of 2026-12-01: class changes (cm3) and the slices they lie on. python rv13_apply.py CASE (cwd: the data repo)."""
import json
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.cli import _apply_case

REL = Path("data/release/final_labels_2026-12-01/logs")
case = sys.argv[1]
d = Path("data/annotation/cases") / case
fin = d / "final" / f"{case}.nii.gz"
qa = Path.home() / "rv13" / "qa"
qa.mkdir(parents=True, exist_ok=True)
if "--no-apply" not in sys.argv:
    _apply_case(d, [], [], 0.7)
meta = json.loads((d / "meta.json").read_text())
axis = int(meta["axis"])
before = volumes.load(REL / f"{case}.nii.gz", np.uint8)
after = volumes.load(fin, np.uint8)
a, b = before.data, after.data
vox = float(np.prod(before.zooms)) / 1e3
ch = a != b
pairs, cnt = np.unique(np.stack([a[ch], b[ch]]), axis=1, return_counts=True) if ch.any() else (np.zeros((2, 0), int), [])
other = tuple(k for k in range(3) if k != axis)
per_z = ch.sum(axis=other)
zs = np.flatnonzero(per_z)
bgdoc = json.loads((d / "background.json").read_text())
doc = {"case": case, "shape_same": a.shape == b.shape, "changed_cm3": round(float(ch.sum()) * vox, 3),
       "changes_cm3": {f"{x}->{y}": round(int(n) * vox, 3) for x, y, n in zip(pairs[0], pairs[1], cnt)},
       "slices": [int(zs.min()), int(zs.max())] if zs.size else None, "slices_n": int(zs.size),
       "top_slices": [[int(z), int(per_z[z])] for z in np.argsort(per_z)[::-1][:10] if per_z[z]],
       "before_cm3": {str(c): round(int(n) * vox, 3) for c, n in enumerate(np.bincount(a.ravel(), minlength=8)) if n},
       "after_cm3": {str(c): round(int(n) * vox, 3) for c, n in enumerate(np.bincount(b.ravel(), minlength=8)) if n},
       "insect_lost_vox": int(((a == 6) & (b != 6)).sum()),
       "label7_same": bool(((a == 7) == (b == 7)).all()),
       "bark_split": bgdoc.get("stats", {}).get("bark_split"),
       "knot_applied": (d / "knot" / "applied.json").exists()}
(qa / f"{case}.diff.json").write_text(json.dumps(doc, indent=1))
print(json.dumps({k: doc[k] for k in ("case", "changed_cm3", "changes_cm3", "slices", "slices_n", "insect_lost_vox",
                                      "label7_same")}), flush=True)
