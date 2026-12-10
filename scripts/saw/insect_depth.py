"""How deep under the bark do the insect galleries go, and how much of them lies in the dry band? Oak's wood-boring
beetles (powderpost beetles among them) eat sapwood, not heartwood, so the galleries' depth is evidence of where the
sapwood ends. python insect_depth.py OUT_DIR CASE... (ANATOMY_DIR as for anatomy_layer). OUT_DIR/<case>.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis import knots  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

ANAT = Path(os.environ.get("ANATOMY_DIR", "data/derived/anatomy/2026-11-26"))
if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[2:]:
        lab = volumes.load(paths(c)[0], np.uint8)
        L, z = lab.data, lab.zooms
        A = volumes.load(ANAT / f"{c}.nii.gz", np.uint8).data
        ins = L == 6
        doc = {"case": c, "insect_cm3": round(float(ins.sum() * np.prod(z) / 1000), 1)}
        if ins.any():
            d = knots.depth_below_bark(L, z)[ins]
            band = A[ins] == 2
            comp, n = ndi.label(ins, np.ones((3, 3, 3), bool))
            # per gallery: its deepest point
            deep = ndi.maximum(knots.depth_below_bark(L, z), comp, index=np.arange(1, n + 1)) if n else []
            vol = ndi.sum(np.ones_like(comp, np.float32), comp, index=np.arange(1, n + 1)) * np.prod(z) if n else []
            big = np.asarray(vol) >= 20.0
            doc.update({"depth_mm_p50_p90_p99": [round(float(v), 1) for v in np.percentile(d, [50, 90, 99])],
                        "share_in_dry_band": round(float(band.mean()), 3),
                        "galleries_20mm3": int(big.sum()),
                        "gallery_max_depth_mm_p50_p90": [round(float(v), 1) for v in
                                                         np.percentile(np.asarray(deep)[big], [50, 90])] if big.any()
                        else None,
                        "share_deeper_than_20mm": round(float((d > 20).mean()), 3),
                        "share_deeper_than_40mm": round(float((d > 40).mean()), 3)})
        (out / f"{c}.json").write_text(json.dumps(doc))
        print(json.dumps(doc), flush=True)
