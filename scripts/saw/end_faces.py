"""End faces of each section, to find sections cut from one stem (docs/NEXT_PHASE.md: "if several sections come from
the same tree, every split must hold out by tree"). Run from the data repo, in a job.

    python end_faces.py OUT_DIR CASE...

For each end of the section, the first clean cross-sections (no label 7, at least MIN_WOOD_FRAC of the log's median
section area) at 0, 2 and 4 mm in: labels and CT (int16), with the pith point of the pith line. Writes
OUT_DIR/<case>.npz: lab_a, ct_a, lab_b, ct_b (3 x H x W each; a = low slice index end), z_a, z_b, pith_a, pith_b
(3 x 2, voxels), sp (in-plane spacing mm), za (spacing along the log).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402

PDIR = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))
MIN_WOOD_FRAC = 0.9
OFFSETS_MM = (0.0, 2.0, 4.0)


def one(case: str, out: Path) -> None:
    lp, cp = paths(case)
    lab = volumes.load(lp, np.uint8)
    L, zooms = lab.data, lab.zooms
    ct = volumes.load(cp).data
    axis = volumes.infer_log_axis(L.shape, zooms)
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    za = float(zooms[axis])
    pith = np.load(pith_choice(case, PDIR)["npz"])["line"].astype(float)
    n = L.shape[axis]
    area = np.zeros(n)
    clean = np.zeros(n, bool)
    for z in range(n):
        s = np.asarray(slice_of(L, axis, z))
        area[z] = (s > 0).sum()
        clean[z] = not (s == 7).any()
    med = np.median(area[clean & (area > 0)])
    ok = np.where(clean & (area >= MIN_WOOD_FRAC * med))[0]
    doc = {"sp": np.array(sp), "za": za}
    for end, z0, step in (("a", int(ok.min()), 1), ("b", int(ok.max()), -1)):
        zs = [z0 + step * int(round(o / za)) for o in OFFSETS_MM]
        doc[f"z_{end}"] = np.array(zs)
        doc[f"lab_{end}"] = np.stack([np.asarray(slice_of(L, axis, z)) for z in zs])
        doc[f"ct_{end}"] = np.stack([np.asarray(slice_of(ct, axis, z)) for z in zs]).astype(np.int16)
        doc[f"pith_{end}"] = np.stack([pith[z] for z in zs])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{case}.npz", **doc)
    print(case, "ends", doc["z_a"].tolist(), doc["z_b"].tolist(), "of", n, flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        one(c, out)
