"""Label changes since the 2026-11-14 release, per class transition (cm3): python change_table.py -> ~/rv8/changes.json
Logs: release logs/<c>.nii.gz vs data/annotation/cases/<c>/final; gold parts: labels_final_v7 vs labels_final_v8."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, nibabel as nib

REL = Path("data/release/final_labels_2026-11-14")


def one(job):
    name, a, b = job
    ia, ib = nib.load(str(a)), nib.load(str(b))
    va = np.asanyarray(ia.dataobj).astype(np.uint8).ravel()
    vb = np.asanyarray(ib.dataobj).astype(np.uint8).ravel()
    ch = va != vb
    n = np.bincount(va[ch].astype(np.int64) * 8 + vb[ch], minlength=64).reshape(8, 8)
    mm3 = float(np.prod(ia.header.get_zooms()[:3]))
    return name, {f"{i}>{j}": round(float(n[i, j]) * mm3 / 1000, 3) for i in range(8) for j in range(8) if n[i, j]}


def main():
    jobs = []
    for f in sorted((REL / "logs").glob("*.nii.gz")):
        c = f.name[:-7]
        jobs.append((c, f, Path("data/annotation/cases") / c / "final" / f"{c}.nii.gz"))
    for f in sorted(Path("data/raw/labels_final_v8").glob("*.nii.gz")):
        jobs.append((f.name[:-7], Path("data/raw/labels_final_v7") / f.name, f))
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        out = dict(ex.map(one, jobs))
    (Path.home() / "rv8" / "changes.json").write_text(json.dumps(out, indent=1))
    print(len(out))


if __name__ == "__main__":
    main()
