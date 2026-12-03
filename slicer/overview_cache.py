"""Small copies of a release's log labels for the 3D overview of all logs (``scripts/slicer_all.sh``).

Each log's labels are block-reduced to voxels of about STEP_MM. A block takes the class of the defect it holds, in the
order insect, crack, rot, knot, bark, ignore, wood (so thin cracks and small holes stay visible at 2 mm). Run with
3D Slicer's own Python, which has numpy and SimpleITK:

    ~/.local/share/Slicer/bin/PythonSlicer slicer/overview_cache.py REL_DIR OUT_DIR

REL_DIR is a release (``logs/<case>.seg.nrrd``); OUT_DIR gets ``<case>.nrrd`` (a plain labelmap, ids as in the
release). A copy newer than its source is kept.
"""
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

STEP_MM = 2.0
# rank of each class id in a block (higher wins): 0 bg, 1 wood, 7 ignore, 4 bark, 2 knot, 3 rot, 5 crack, 6 insect
RANK = np.array([0, 1, 4, 5, 3, 6, 7, 2], np.uint8)
CLASS_OF_RANK = np.argsort(RANK).astype(np.uint8)


def reduce(src: Path, dst: Path) -> str:
    img = sitk.ReadImage(str(src))
    a = sitk.GetArrayViewFromImage(img)                      # z, y, x
    sp = img.GetSpacing()                                     # x, y, z
    f = [max(1, int(round(STEP_MM / s))) for s in sp]
    fx, fy, fz = f
    nz, ny, nx = a.shape[0] // fz, a.shape[1] // fy, a.shape[2] // fx
    r = RANK[a[:nz * fz, :ny * fy, :nx * fx]]
    r = r.reshape(nz, fz, ny, fy, nx, fx).max(axis=(1, 3, 5))
    out = sitk.GetImageFromArray(CLASS_OF_RANK[r])
    out.SetSpacing([s * k for s, k in zip(sp, f)])
    out.SetDirection(img.GetDirection())
    out.SetOrigin(img.TransformContinuousIndexToPhysicalPoint([(k - 1) / 2.0 for k in f]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part.nrrd")
    sitk.WriteImage(out, str(tmp), True)
    tmp.replace(dst)
    return f"{src.name[:-9]}: {a.shape[::-1]} -> {out.GetSize()} (blocks {f})"


def main(rel_dir: str, out_dir: str) -> None:
    logs = sorted(Path(rel_dir, "logs").glob("*.seg.nrrd"))
    if not logs:
        sys.exit(f"no logs/*.seg.nrrd under {rel_dir}")
    for i, src in enumerate(logs, 1):
        dst = Path(out_dir) / (src.name[:-len(".seg.nrrd")] + ".nrrd")
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        print(f"[{i}/{len(logs)}] {reduce(src, dst)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
