"""A per-log learned filter for knot (or insect) candidates, trained on the user's drawings (round 5 phase 2, 2026-11-14).

As `bark.refine.learn_presence` learns where DUB_4's bark is from the user's bark and wood drawings, this learns what a
knot looks like in one log from the voxels the user drew as Knot (positive) and drew as Healthy wood or Bark over knot
labels (negative): a logistic regression on a few CT features per voxel (`features`: the grey, the local mean and
spread at about 1 and 3 mm, the depth under the bark when given). It is held out by drawing (each pin predicted by a
model fitted on the others) and used
only when at least MIN_ACC of the held-out voxels come out right, and only for the logs listed in
configs/rulings/appearance.json (written from the cluster probe). It only removes candidates: a 3D component of the
class whose voxels average a probability below 0.5 becomes Healthy wood (its tissue; air stays as it is). It never
adds a class where there was none.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark.refine import _logit

WOOD, KNOT, INSECT = 1, 2, 6
MIN_N = 20             # drawn voxels of each side, at least
MIN_ACC = 0.9
PAD_MM = 4.0
RULINGS = Path(__file__).resolve().parents[3] / "configs" / "rulings" / "appearance.json"


def features(ct: np.ndarray, voxels: Tuple[np.ndarray, ...], zooms: Sequence[float], depth_mm: Optional[np.ndarray] = None,
             chunk: int = 64, axis: int = 2) -> np.ndarray:
    """Per voxel of *voxels* (np.nonzero form): grey, mean and sd over a cube of about 1 mm and of about 3 mm, and the
    voxel's distance below the bark layer edge in mm when *depth_mm* gives it. Computed in chunks of *chunk* slices
    along *axis*, each over its own padded box, so a large component is never filtered as one box."""
    v = tuple(np.asarray(i, int) for i in voxels)
    ncol = 5 + (depth_mm is not None)
    out = np.zeros((len(v[0]), ncol), np.float32)
    if not len(v[0]):
        return out
    pad = [int(np.ceil(PAD_MM / z)) for z in zooms]
    zs = v[axis]
    for z0 in range(int(zs.min()), int(zs.max()) + 1, chunk):
        sel = np.flatnonzero((zs >= z0) & (zs < z0 + chunk))
        if not sel.size:
            continue
        w = tuple(i[sel] for i in v)
        o = tuple(slice(max(int(i.min()) - p, 0), min(int(i.max()) + p + 1, s)) for i, p, s in zip(w, pad, ct.shape))
        C = np.asarray(ct[o], np.float32)
        loc = tuple(i - s.start for i, s in zip(w, o))
        cols = [C[loc]]
        for mm in (1.0, 3.0):
            size = [max(int(round(mm / z)), 1) * 2 + 1 for z in zooms]
            m = ndi.uniform_filter(C, size)
            sq = ndi.uniform_filter(C * C, size)
            cols += [m[loc], np.sqrt(np.maximum(sq[loc] - m[loc] ** 2, 0.0))]
        out[sel, :5] = np.stack(cols, 1)
    if depth_mm is not None:
        out[:, 5] = np.asarray(depth_mm, np.float32)
    return out


def fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """The model from drawn voxels (features, is the class?, which drawing), with its held-out accuracy: each drawing
    predicted by a model fitted on the others. `used` when that accuracy is at least MIN_ACC."""
    y = np.asarray(y, bool)
    model = {"n_pos": int(y.sum()), "n_neg": int((~y).sum()), "acc": None, "used": False}
    if min(model["n_pos"], model["n_neg"]) < MIN_N:
        return model
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mu) / sd
    hits = held = 0
    for g in np.unique(groups):
        test = groups == g
        if y[~test].all() or not y[~test].any():
            continue
        beta = _logit(Z[~test], y[~test])
        hits += int((((np.c_[Z[test], np.ones(test.sum())] @ beta) > 0) == y[test]).sum())
        held += int(test.sum())
    model.update(mu=mu.tolist(), sd=sd.tolist(), beta=_logit(Z, y).tolist(), acc=round(hits / held, 4) if held else None)
    model["used"] = bool(model["acc"] is not None and model["acc"] >= MIN_ACC)
    return model


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    """The probability of the class per row of *X*."""
    Z = (X - np.asarray(model["mu"])) / np.asarray(model["sd"])
    return 1.0 / (1.0 + np.exp(-np.clip(np.c_[Z, np.ones(len(Z))] @ np.asarray(model["beta"]), -30, 30)))


def filter_candidates(labels: np.ndarray, ct: np.ndarray, cls: int, model: dict, zooms: Sequence[float],
                      air: Optional[float] = None) -> Tuple[np.ndarray, Dict[str, int]]:
    """The labels with the components of *cls* unlike the drawn ones made Healthy wood (module doc); counts. *air*: the
    CT of air; voxels below the midpoint of air and the component's own median stay as they are (insect holes)."""
    out = np.array(labels, np.uint8, copy=True)
    stats = {"kept": 0, "removed": 0, "removed_vox": 0}
    if not model.get("used"):
        return out, stats
    lab, n = ndi.label(out == cls, np.ones((3, 3, 3), bool))
    for i, o in enumerate(ndi.find_objects(lab), start=1):
        if o is None:
            continue
        m = lab[o] == i
        v = tuple(a + s.start for a, s in zip(np.nonzero(m), o))
        if float(predict(model, features(ct, v, zooms)).mean()) >= 0.5:
            stats["kept"] += 1
            continue
        if air is not None:
            g = np.asarray(ct[o], np.float32)
            m &= g > (air + float(np.median(g[m]))) / 2.0
        out[o][m] = WOOD
        stats["removed"] += 1
        stats["removed_vox"] += int(m.sum())
    return out, stats


def ruled_logs(path: Path = RULINGS) -> Dict[str, dict]:
    """{case: {"classes": [...], ...}} from configs/rulings/appearance.json; {} without it."""
    p = Path(path)
    return json.loads(p.read_text()).get("logs", {}) if p.exists() else {}
