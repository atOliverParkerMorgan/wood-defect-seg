"""Round 6: bark presence features per column (bark.refine.presence_features), for a pooled model across logs.

python scripts/review2/round6_presence.py drawn CASE OUT_DIR    the columns the author drew bark or wood at the surface
                                                                 (all releases; every 3rd slice with drawings)
python scripts/review2/round6_presence.py all CASE OUT_DIR      every column of every EVERY-th slice
python scripts/review2/round6_presence.py pins CASE OUT_DIR     the columns of the author's Bark / Healthy wood clicks
                                                                 (pins without drawing, review 2 round 1-2)
Writes OUT_DIR/<case>_<mode>.npz: X (columns x features), y (drawn: 1 bark, 0 wood; all: -1), z, angle index, the
layer's bark there (has), its thickness (mm). The features are the four of round 4 (outer bark brighter than the wood
under it, rays continuing to the surface, the seam's depth, the outer layer's texture).
"""
import json
import sys
from pathlib import Path

import numpy as np

from wood_seg.annotation import pins as P
from wood_seg.annotation import volumes
from wood_seg.annotation.bark import refine as R
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import air_threshold

EVERY = 12


def main(mode, case, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    ct = volumes.load(meta["ct"]).data
    layer = volumes.load(R.layer_path(d / "bark"), np.uint8).data
    sp = [z for k, z in enumerate(zooms) if k != ax]
    thr = float(air_threshold(ct))
    clicks = {}
    if mode == "drawn":
        hints = P.layer_hints(case, P.reach(d, ct.shape[ax]), ct.shape[ax], zooms=zooms)
        zs = sorted(hints)[::3]
    elif mode == "pins":
        hints = {}
        for pin in P.load(case):
            T = P.NAMES[pin["target"]]
            if T in (P.BARK, P.WOOD) and not pin.get("parts") and not pin.get("stroke") and pin.get("view", "x") == "x":
                clicks.setdefault(int(pin["z"]), []).append((int(pin["x"]), int(pin["y"]), int(T == P.BARK)))
        zs = sorted(clicks)
    else:
        hints = {}
        zs = list(range(0, ct.shape[ax], EVERY))
    X, Y, Z, A, H, T = [], [], [], [], [], []
    for z in zs:
        L = np.asarray(slice_of(layer, ax, z))
        got = R._polar_slice(R._slab(ct, ax, z), L, sp, thr)
        if got is None:
            continue
        c, th, rs, dep, Pi, lay, surf = got
        wood = lay == R.WOOD
        fw = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
        has = (lay == R.BARK).any(axis=0) & (fw > 0)
        thick = np.where(has, dep[np.maximum(fw, 0)] - np.where(surf >= 0, dep[np.maximum(surf, 0)], np.nan), np.nan)
        F = R.presence_features(Pi, surf)
        if mode == "pins":
            y = np.full(len(surf), -1, np.int8)
            for x0, y0, isb in clicks[z]:
                t = np.arctan2((x0 - c[0]) * sp[0], (y0 - c[1]) * sp[1]) % (2 * np.pi)
                y[int(round(t / (2 * np.pi) * R.N_THETA)) % R.N_THETA] = isb
            ok = (y >= 0) & (surf >= 0)
        elif mode == "drawn":
            polar = [(Tc, fill, R.unwrap(m.astype(np.uint8), c, th, rs, sp, order=0)[1] > 0)
                     for Tc, fill, m in R._hint_masks(hints, z, L.shape)]
            cols = R.drawn_columns(polar, surf)
            ok = cols > 0
            y = (cols == 2).astype(np.int8)
        else:
            ok = surf >= 0
            y = np.full(len(surf), -1, np.int8)
        ok &= np.isfinite(F).all(axis=1)
        if not ok.any():
            continue
        X.append(F[ok].astype(np.float32))
        Y.append(y[ok])
        Z.append(np.full(int(ok.sum()), z, np.int32))
        A.append(np.flatnonzero(ok).astype(np.int16))
        H.append(has[ok])
        T.append(thick[ok].astype(np.float32))
    if not X:
        print(case, mode, "no columns")
        return
    np.savez_compressed(out / f"{case}_{mode}.npz", X=np.concatenate(X), y=np.concatenate(Y), z=np.concatenate(Z),
                        a=np.concatenate(A), has=np.concatenate(H), thick=np.concatenate(T))
    yy = np.concatenate(Y)
    print(case, mode, "columns", len(yy), "bark drawn", int((yy == 1).sum()), "wood drawn", int((yy == 0).sum()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
