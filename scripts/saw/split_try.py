"""Re-run `knots.split_merged` on the flagged spot-check knots alone (fast iteration on the splitter). In a job:
python split_try.py SPOT_EVAL_JSON KEY_JSON (RELEASE and KDIR as for spot_eval)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

KDIR = Path(os.environ.get("KDIR", "data/derived/knots/2026-11-20"))
if __name__ == "__main__":
    ev = {r["id"]: r for r in json.loads(Path(sys.argv[1]).read_text())}
    key = json.loads(Path(sys.argv[2]).read_text())
    cases = sorted({r["case"] for r in key if ev[r["id"]].get("lobe_bins", 0) >= knots.SPLIT_LOBE_BINS})
    for case in cases:
        lab = volumes.load(paths(case)[0], np.uint8)
        axis = volumes.infer_log_axis(lab.data.shape, lab.zooms)
        inst = volumes.load(KDIR / f"{case}.nii.gz").data
        for r in key:
            if r["case"] != case:
                continue
            row = dict(ev[r["id"]])
            if row.get("lobe_bins", 0) < knots.SPLIT_LOBE_BINS:
                continue
            k = int(r["knot"])
            one = np.where(inst == k, k, 0).astype(np.int32)
            row["knot"] = k
            _, n, _ = knots.split_merged(one, [row], lab.zooms, axis)
            print(r["id"], case, k, "parts", n, flush=True)
