"""Gold crack codes with the review-fixes crack rules: data/annotation/gold_crack_v2/<part>/crack/ (gold_crack, the
2026-10-13 codes, and labels_crack_v2 stay untouched). python gold_crack_v2.py <part index>"""
import json, sys
from pathlib import Path
import numpy as np
from wood_seg.annotation import volumes
from wood_seg.annotation.crack.commands import gold_part
from wood_seg.annotation.final_gold import GOLD_BARK, GOLD_V2, IMAGES, parts
case = parts()[int(sys.argv[1])]
out = Path("data/annotation/gold_crack_v2")
scratch = Path.home() / "review_fix" / "gold_crack_v2_labels"
stats = gold_part(case, IMAGES, GOLD_V2, GOLD_BARK, out, scratch)
old = volumes.load(Path("data/annotation/gold_crack") / case / "crack/codes.nii.gz", np.uint8).data
new = volumes.load(out / case / "crack/codes.nii.gz", np.uint8).data
cmp = {f"{k}": [int((old == k).sum()), int((new == k).sum())] for k in range(5)}
print(case, "codes old->new per code", cmp, "transverse", stats["transverse_vox"], flush=True)
(Path.home() / "review_fix" / "qa" / f"{case}.goldcrack.json").write_text(json.dumps({"case": case, "codes_old_new": cmp, "stats": stats}, indent=1))
