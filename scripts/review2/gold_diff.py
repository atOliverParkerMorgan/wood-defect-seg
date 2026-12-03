"""Class changes between two gold label sets, per part: python scripts/review2/gold_diff.py OLD_DIR NEW_DIR

One JSON line per part: the changed voxels as {"<old>-><new>": cm3}, and bark cm3 before/after."""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

NAMES = ["bg", "wood", "knot", "rot", "bark", "crack", "insect", "ign"]


def main(old_dir, new_dir):
    for p in sorted(Path(new_dir).glob("*.nii.gz")):
        a_img = nib.load(str(Path(old_dir) / p.name))
        a = np.asarray(a_img.dataobj, np.uint8)
        b = np.asarray(nib.load(str(p)).dataobj, np.uint8)
        vox = float(np.prod(a_img.header.get_zooms()[:3])) / 1e3
        d = a != b
        pairs = np.bincount(a[d].astype(np.int64) * 8 + b[d], minlength=64)
        print(json.dumps({"case": p.name[: -len(".nii.gz")],
                          "changed": {f"{NAMES[k // 8]}->{NAMES[k % 8]}": round(n * vox, 2)
                                      for k, n in enumerate(pairs) if n},
                          "bark_cm3": [round(float((a == 4).sum()) * vox, 1), round(float((b == 4).sum()) * vox, 1)]}),
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
