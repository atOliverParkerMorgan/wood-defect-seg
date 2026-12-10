"""Released labels inside each anatomy layer value, per log: python layer_label_mix.py OUT_DIR CASE... (ANATOMY_DIR
default data/derived/anatomy/2026-11-26). Writes OUT_DIR/<case>.json {layer value: {label: voxels}}."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402

ANAT = Path(os.environ.get("ANATOMY_DIR", "data/derived/anatomy/2026-11-26"))
if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[2:]:
        L = volumes.load(paths(c)[0], np.uint8).data
        A = volumes.load(ANAT / f"{c}.nii.gz", np.uint8).data
        mix = {}
        for v in (2, 3, 5):
            m = A == v
            if m.any():
                lab, cnt = np.unique(L[m], return_counts=True)
                mix[str(v)] = {str(int(a)): int(b) for a, b in zip(lab, cnt)}
        (out / f"{c}.json").write_text(json.dumps(mix))
        print(c, mix, flush=True)
