"""Step 5 follow-up: background enclosed in the log (not connected to the air around it), and how much of it the
crack codes made background (a crack piece the redraw dropped: its air becomes background).

python interior_bg.py log <index> | gold <index>   -> ~/final_run/qa/<name>.interior_bg.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes

HOME = Path.home() / "final_run"


def main():
    kind, i = sys.argv[1], int(sys.argv[2])
    if kind == "log":
        root = Path("data/annotation/cases")
        name = sorted(d.name for d in root.iterdir() if (d / "meta.json").exists())[i]
        lab = volumes.load(root / name / "final" / f"{name}.nii.gz", np.uint8)
        code = volumes.load(root / name / "crack" / "codes.nii.gz", np.uint8).data
        before = volumes.load(HOME / "final_before" / f"{name}.nii.gz", np.uint8).data
    else:
        from wood_seg.annotation.final_gold import FINAL, GOLD_CRACK, GOLD_V2, parts

        name = parts()[i]
        lab = volumes.load(FINAL / f"{name}.nii.gz", np.uint8)
        code = volumes.load(GOLD_CRACK / name / "crack" / "codes.nii.gz", np.uint8).data
        before = volumes.load(GOLD_V2 / f"{name}.nii.gz", np.uint8).data
    zooms = lab.zooms
    lab = lab.data
    vox = float(np.prod(zooms))
    bg = (lab == 0) | (lab == 7)                       # the ignore ends are open to the outside air too
    cc, k = ndi.label(bg)
    border = np.zeros(k + 1, bool)
    for ax in range(3):
        for end in (0, -1):
            idx = [slice(None)] * 3
            idx[ax] = end
            border[np.unique(cc[tuple(idx)])] = True
    border[0] = False
    interior = (lab == 0) & ~border[cc]
    near_bark = ndi.binary_dilation(lab == 4, iterations=2)
    from_code = interior & (code == 3)
    sizes = np.bincount(cc[interior], minlength=k + 1)
    comp_ids = np.nonzero(sizes)[0]
    doc = {"name": name, "interior_bg_cm3": round(interior.sum() * vox / 1e3, 3),
           "interior_bg_near_bark_cm3": round((interior & near_bark).sum() * vox / 1e3, 3),
           "interior_bg_from_crack_code_cm3": round(from_code.sum() * vox / 1e3, 3),
           "interior_from_code_was": {str(c): int(n) for c, n in enumerate(np.bincount(before[from_code], minlength=8)) if n},
           "interior_bg_was_before": {str(c): int(n) for c, n in enumerate(np.bincount(before[interior], minlength=8)) if n},
           "interior_components": int(comp_ids.size),
           "largest_components_vox": sorted(sizes[comp_ids].tolist(), reverse=True)[:10]}
    (HOME / "qa").mkdir(parents=True, exist_ok=True)
    (HOME / "qa" / f"{name}.interior_bg.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc), flush=True)


if __name__ == "__main__":
    main()
