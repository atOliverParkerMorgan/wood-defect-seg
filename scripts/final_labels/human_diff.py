"""Step 5 follow-up: for each human decision the QA found not reflected, its labels before the final run (the backup)
and after, and the crack codes over it, so the step that changed it can be named.

python human_diff.py <log> [<log> ...]   -> ~/final_run/qa/<log>.human_diff.json
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.components import bbox_slices, label_class

HOME = Path(os.environ.get("FINAL_RUN_HOME", str(Path.home() / "final_run")))   # ~/review_fix for the 2026-10-19 run


def main():
    for case in sys.argv[1:]:
        q = json.loads((HOME / "qa" / f"{case}.qa.json").read_text())
        rows = q.get("human", {}).get("not_reflected", [])
        if not rows:
            continue
        d = Path("data/annotation/cases") / case
        meta = json.loads((d / "meta.json").read_text())
        recs = {r["id"]: r for r in json.loads((d / "components.json").read_text())}
        voters = [volumes.load(p, np.uint8).data for p in meta["voters"]]
        before = volumes.load(HOME / "final_before" / f"{case}.nii.gz", np.uint8).data
        after = volumes.load(d / "final" / f"{case}.nii.gz", np.uint8).data
        code = volumes.load(d / "crack" / "codes.nii.gz", np.uint8).data
        by_cls, out = {}, []
        for row in rows:
            r = recs[row["id"]]
            c = int(r["cls"])
            if c not in by_cls:
                by_cls[c] = label_class(voters, c)[1]
            sl = bbox_slices(r)
            comp = by_cls[c][sl] == r["k"]
            hist = lambda a: dict(Counter(int(x) for x in a[sl][comp].tolist()).most_common(5))  # noqa: E731
            out.append({**row, "before": hist(before), "after": hist(after), "crack_code": hist(code)})
        (HOME / "qa" / f"{case}.human_diff.json").write_text(json.dumps(out, indent=1))
        print(case, len(out), flush=True)


if __name__ == "__main__":
    main()
