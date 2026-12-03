"""Round 7: why the round-6 bare-wood gate kept bark where the author now draws wood (and what it says where they draw
bark). Per column of the new drawings (release NEW_RELEASE), on the layer the author drew on:

python scripts/review2/round7_bare.py CASE[:LAYER_FILE] ...      (repo root, compute node)

One JSON line per case: for drawn-wood columns where that layer has bark, and for drawn-bark columns, counts by
(pooled presence p < BARE_P, models' consensus bark within MODELS_MM of the surface, layer bark <= BARE_THIN_MM), and
quantiles of p and of the thickness; plus the same counts over all bark columns of the slices (the gate's base rate).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from wood_seg.annotation import pins as P
from wood_seg.annotation import volumes
from wood_seg.annotation.bark import refine as R
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import air_threshold

NEW = os.environ.get("NEW_RELEASE", "2026-11-18")


def _q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [round(float(x), 2) for x in np.percentile(v, [10, 50, 90])] if v.size else []


def main(spec):
    case, _, layer_file = spec.partition(":")
    d = Path("data/annotation/cases") / case
    meta = json.loads((d / "meta.json").read_text())
    ax, zooms = int(meta["axis"]), [float(z) for z in meta["zooms"]]
    ct = volumes.load(meta["ct"]).data
    layer = volumes.load(layer_file or R.layer_path(d / "bark"), np.uint8).data
    cons = volumes.load(d / "consensus.nii.gz", np.uint8).data == 4
    sp = [z for k, z in enumerate(zooms) if k != ax]
    thr = float(air_threshold(ct))
    pooled = R.load_pooled()
    root = Path(tempfile.mkdtemp())
    (root / "pins_new.json").write_text(json.dumps({"pins": [p for p in P.load(case) if p.get("release") == NEW]}))
    hints = P.layer_hints(case, P.reach(d, ct.shape[ax]), ct.shape[ax], root=root, zooms=zooms)
    out = {"case": case, "wood_on_bark": {}, "bark": {}, "all_bark": {}}
    pw, tw, pb, tb = [], [], [], []
    for z in sorted(hints)[::2]:
        L = np.asarray(slice_of(layer, ax, z))
        got = R._polar_slice(R._slab(ct, ax, z), L, sp, thr)
        if got is None:
            continue
        c, th, rs, dep, Pi, lay, surf = got
        wood = lay == R.WOOD
        fw = np.where(wood.any(axis=0), np.argmax(wood, axis=0), -1)
        has = (lay == R.BARK).any(axis=0) & (fw > 0) & (surf >= 0)
        thick = np.where(has, (fw - surf) * R.DR, np.nan)
        pres = R.predict_presence(pooled, R.presence_features(Pi, surf))
        _, mb = R.unwrap(slice_of(cons, ax, z).astype(np.uint8), c, th, rs, sp, order=0)
        seen = R._rows_below((mb > 0).astype(np.uint8), surf, 0.0, R.MODELS_MM).any(axis=0) & (surf >= 0)
        polar = [(T, fill, R.unwrap(m.astype(np.uint8), c, th, rs, sp, order=0)[1] > 0)
                 for T, fill, m in R._hint_masks(hints, z, L.shape)]
        cols = R.drawn_columns(polar, surf)            # 1 wood to the surface, 2 bark
        for key, sel in (("wood_on_bark", (cols == 1) & has), ("bark", cols == 2), ("all_bark", has)):
            for a, b, t in zip(pres[sel] < R.BARE_P, seen[sel], thick[sel] <= R.BARE_THIN_MM):
                k = f"p<{R.BARE_P}:{int(a)} models:{int(b)} thin:{int(t)}"
                out[key][k] = out[key].get(k, 0) + 1
        pw += list(pres[(cols == 1) & has]); tw += list(thick[(cols == 1) & has])
        pb += list(pres[cols == 2]); tb += list(thick[cols == 2])
    out.update(p_wood_on_bark=_q(pw), thick_wood_on_bark=_q(tw), p_bark=_q(pb), thick_bark=_q(tb))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
