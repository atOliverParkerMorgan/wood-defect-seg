"""Crack scores that can be pooled per log: Dice, surface Dice at 1 mm and clDice (per-slice centre lines).

Cracks are thin, so a one-voxel shift moves Dice a lot; surface Dice and clDice say whether the crack is in
the right place and found along its length.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.redraw import STRUCT26

NSD_MM = 1.0


def _crop(pred: np.ndarray, gold: np.ndarray, pad: int = 3):
    m = pred | gold
    if not m.any():
        return None
    out = []
    for ax in range(3):
        other = tuple(i for i in range(3) if i != ax)
        idx = np.flatnonzero(m.any(axis=other))
        out.append(slice(max(int(idx[0]) - pad, 0), min(int(idx[-1]) + 1 + pad, m.shape[ax])))
    return tuple(out)


def scores(pred: np.ndarray, gold: np.ndarray, zooms: Sequence[float], axis: int) -> Dict[str, List[int]]:
    from skimage.morphology import skeletonize

    pred = np.asarray(pred, bool)
    gold = np.asarray(gold, bool)
    out = {"dice": [int((pred & gold).sum()), int((pred & ~gold).sum()), int((~pred & gold).sum())],
           "nsd1": [0, 0], "cl": [0, 0, 0, 0]}
    sl = _crop(pred, gold)
    if sl is None:
        return out
    P, G = np.ascontiguousarray(pred[sl]), np.ascontiguousarray(gold[sl])
    bP = P & ~ndi.binary_erosion(P, STRUCT26)
    bG = G & ~ndi.binary_erosion(G, STRUCT26)
    ok = 0
    if bP.any() and bG.any():
        ok = int((ndi.distance_transform_edt(~bP, sampling=zooms)[bG] <= NSD_MM).sum())
        ok += int((ndi.distance_transform_edt(~bG, sampling=zooms)[bP] <= NSD_MM).sum())
    out["nsd1"] = [ok, int(bP.sum() + bG.sum())]
    cl = [0, 0, 0, 0]
    for z in range(P.shape[axis]):
        p, g = np.take(P, z, axis), np.take(G, z, axis)
        if p.any():
            s = skeletonize(p)
            cl[0] += int(g[s].sum())
            cl[1] += int(s.sum())
        if g.any():
            s = skeletonize(g)
            cl[2] += int(p[s].sum())
            cl[3] += int(s.sum())
    out["cl"] = cl
    return out


def summarize(counts: Iterable[Dict[str, List[int]]]) -> Dict[str, float]:
    tot = {"dice": np.zeros(3), "nsd1": np.zeros(2), "cl": np.zeros(4)}
    for c in counts:
        for k in tot:
            tot[k] += np.asarray(c[k], float)
    tp, fp, fn = tot["dice"]
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else math.nan
    nsd = tot["nsd1"][0] / tot["nsd1"][1] if tot["nsd1"][1] else math.nan
    a, b, c, d = tot["cl"]
    tprec = a / b if b else math.nan
    tsens = c / d if d else math.nan
    cld = 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) else math.nan
    return {"dice": float(dice), "nsd1": float(nsd), "cldice": float(cld)}
