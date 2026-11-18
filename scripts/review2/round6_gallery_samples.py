"""Round 6 calibration: the cross-section holes `voids.galleries` would make Insect on a log's released labels, one row
per 2-D blob (slice, centre, area, length, width, distance to wood, depth under the surface, mean grey, whether a new
Insect drawing touches it) and crops of a random sample (CT, labels before) for a look.

python scripts/review2/round6_gallery_samples.py CASE OUT_DIR [N_SAMPLES [LABELS]]   (cwd: the data repo, on a compute node)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import background, volumes
from wood_seg.annotation import pins as P
from wood_seg.annotation import voids as V
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import air_threshold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round5_probe import pin_voxels  # noqa: E402

H = 24


def main(case, out_dir, n_samples=60, labels=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    lab = volumes.load(labels or d / "final" / f"{case}.nii.gz", np.uint8).data
    ct = volumes.load(meta["ct"]).data
    inside = background.log_masks(ct, ax, zooms)[0]
    thr = float(air_threshold(ct))
    clear = (V.air_level(ct, inside) + thr) / 2.0
    out = np.array(lab, np.uint8, copy=True)
    V.galleries(out, ct, inside, zooms, clear, ax)
    drawn = np.zeros(lab.shape, bool)
    for pin in P.load(case):
        if pin.get("release") == "2026-11-14" and P.NAMES[pin["target"]] == P.INSECT:
            v = pin_voxels(pin, zooms)
            v = v[np.all((v >= 0) & (v < lab.shape), axis=1)]
            drawn[tuple(v.T)] = True
    sp = [z for k, z in enumerate(zooms) if k != ax]
    rows = []
    s8 = np.ones((3, 3), bool)
    for z in range(lab.shape[ax]):
        ch = np.asarray(slice_of(out, ax, z)) != np.asarray(slice_of(lab, ax, z))
        if not ch.any():
            continue
        L0 = np.asarray(slice_of(lab, ax, z))
        I = np.asarray(slice_of(inside, ax, z), bool)
        C = np.asarray(slice_of(ct, ax, z), np.float32)
        dep = ndi.distance_transform_edt(np.pad(I, 1), sampling=sp)[1:-1, 1:-1]
        dw = ndi.distance_transform_edt(L0 != V.WOOD, sampling=sp)
        Dr = ndi.binary_dilation(np.asarray(slice_of(drawn, ax, z)), s8, iterations=2)
        bl, k = ndi.label(ch, s8)
        for i, o in enumerate(ndi.find_objects(bl), 1):
            b = bl[o] == i
            pts = (np.argwhere(b) + [s.start for s in o]) * sp
            ln, wd = V._blob_shape(pts)
            cy, cx = (int(np.mean(np.nonzero(b)[j]) + o[j].start) for j in (0, 1))
            rows.append({"z": z, "x": cy, "y": cx, "mm2": round(float(b.sum()) * sp[0] * sp[1], 2),
                         "len": round(ln, 2), "wid": round(wd, 2), "to_wood": round(float(dw[o][b].min()), 2),
                         "depth": round(float(dep[o][b].min()), 2), "grey": round(float(C[o][b].mean()), 1),
                         "from": int(np.bincount(L0[o][b]).argmax()), "drawn": bool(Dr[o][b].any())})
    (out_dir / f"{case}_blobs.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(rows), min(n_samples, len(rows)), replace=False) if rows else []
    crops = []
    for j in pick:
        r = rows[j]
        sl = [slice(None)] * 3
        sl[ax] = r["z"]
        x0, y0 = max(r["x"] - H, 0), max(r["y"] - H, 0)
        c2 = np.asarray(ct[tuple(sl)])[x0:x0 + 2 * H, y0:y0 + 2 * H]
        l2 = np.asarray(lab[tuple(sl)])[x0:x0 + 2 * H, y0:y0 + 2 * H]
        o2 = np.asarray(out[tuple(sl)])[x0:x0 + 2 * H, y0:y0 + 2 * H]
        if c2.shape == (2 * H, 2 * H):
            crops.append((j, c2, l2, o2))
    np.savez_compressed(out_dir / f"{case}_crops.npz", idx=np.array([c[0] for c in crops]),
                        ct=np.stack([c[1] for c in crops]) if crops else np.zeros((0, 2 * H, 2 * H)),
                        before=np.stack([c[2] for c in crops]) if crops else np.zeros((0, 2 * H, 2 * H)),
                        after=np.stack([c[3] for c in crops]) if crops else np.zeros((0, 2 * H, 2 * H)))
    print(case, len(rows), "blobs", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 60, sys.argv[4] if len(sys.argv) > 4 else None)
