"""background.air_in_bark on a log's final labels (bubbles still Background there): python bubble_try.py CASE..."""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib
from wood_seg.annotation import background as bg
for case in sys.argv[1:]:
    d = Path("data/annotation/cases") / case
    meta = json.load(open(d / "meta.json"))
    ct = np.asarray(nib.load(meta["ct"]).dataobj)
    lab = np.asarray(nib.load(str(d / "final" / f"{case}.nii.gz")).dataobj, np.uint8)
    layer = np.asarray(nib.load(str(d / "bark" / "layer_refined.nii.gz")).dataobj, np.uint8)
    log = bg.log_masks(ct, int(meta["axis"]), meta["zooms"])[0]
    del ct
    out, n = bg.air_in_bark(lab.copy(), log, meta["zooms"], layer)
    v = float(np.prod(meta["zooms"])) / 1000
    print(case, "bubble voxels", n, "cm3", round(n * v, 2), flush=True)
