"""The user's pins as local corrections: the last labelling step before label 7 (review 2, 2026-10-27).

On the review page of 2026-10-26 the user pinned 504 spots on 28 logs, each with the class it should be (or a comment
Claude reads as one: `targets`), and asked for fixes by hand where a rule cannot do them ("if this or anything else is too
hard to do algorithmically do the fixes manually"). The rules of the review run fix the patterns; this step makes every
pin hold, with a correction of the structure the pin sits on, not of one voxel:

- Bark (from wood or knot): tissue from the surface down to the pin's depth (plus MARGIN_MM), within R_BARK_MM of the
  pin in the cross-section; from Background on material (a loose bark plate): the material piece at the pin;
- Healthy wood from Bark: bark from the pin's depth (minus MARGIN_MM) down, within R_BARK_MM;
- Insect damage, Crack, Rot on a defect piece (crack, insect, rot or air): that piece at the pin, within R_HOLE_MM,
  R_CRACK_MM or R_ROT_MM;
- Insect damage, Crack on tissue: the voxels darker than the tissue around the pin (darkness at least DARK, DARK_CRACK
  for a crack's faint line, against the median of the window's tissue: a thin crack in a bright knot is dark there, dark
  bark is not) connected to the darkest voxel within SEED_VOX of the pin; at most CAP_VOX, else only those within
  R_CAP_MM of the pin; an insect pin also takes a small crack speck (SPECK_VOX) beside it;
- Rot on tissue: the darker-than-wood voxels (ROT_DARK) connected to the pin within R_ROT_MM, closed with a
  CLOSE_MM ball (the walls between the voids of cubical rot are rot too: DUB_36);
- Knot (from wood): the voxels at least as bright as the pin's neighbourhood less KNOT_TOL connected to it, R_KNOT_MM;
- Healthy wood from knot, crack, rot or insect: the piece of that class at the pin within R_PIECE_MM (material only;
  air becomes Background); from Background: the air within R_AIR_MM (the user calls it wood);
- Background from tissue or a defect: air within R_AIR_MM (below the air threshold plus BG_TOL of the way to wood: the
  gap between bark plates is partial volume).

A pin holds when its class lies on its voxel or a neighbour in the cross-section (the user clicked on a structure a
voxel or two wide).

Along the log a correction reaches *half* slices each way: half the distance between the page's frames, so the pins of
one frame stand for the stretch of log around it. Only the classes named above change. A pin whose voxel already has
its class is left alone.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

BACKGROUND, WOOD, KNOT, ROT, BARK, CRACK, INSECT = 0, 1, 2, 3, 4, 5, 6
NAMES = {"Background": BACKGROUND, "Healthy wood": WOOD, "Knot": KNOT, "Rot": ROT, "Bark": BARK, "Crack": CRACK,
         "Insect damage": INSECT}
PINS = Path("data/annotation/human_review2")
R_BARK_MM = 6.0
R_HOLE_MM = 4.0
R_CRACK_MM = 6.0
R_ROT_MM = 10.0
R_KNOT_MM = 12.0
R_PIECE_MM = 8.0
R_AIR_MM = 3.0
MARGIN_MM = 0.75
DARK = 0.35
DARK_CRACK = 0.2
SPECK_VOX = 200.0
BG_TOL = 0.25
SEED_VOX = 3
ROT_DARK = 0.15
KNOT_TOL = 0.12
CAP_VOX = 3000.0
R_CAP_MM = 3.0
CLOSE_MM = 2.0
PARAMS = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, float)}


def load(case: str, root: Path = PINS) -> List[dict]:
    """The pins of *case* with a target class, from every pins_*.json under *root* (later exports win by id)."""
    by_id: Dict[str, dict] = {}
    for p in sorted(Path(root).glob("pins_*.json")) if Path(root).is_dir() else []:
        for pin in json.loads(p.read_text()).get("pins", []):
            if pin.get("case") == case and pin.get("target") in NAMES:
                by_id[pin["id"]] = pin
    return list(by_id.values())


def _window(p: Tuple[int, int, int], r_mm: float, half: int, zooms, shape, axis: int):
    pad = [int(np.ceil(r_mm / z)) + 1 for z in zooms]
    pad[axis] = half
    return tuple(slice(max(c - q, 0), min(c + q + 1, s)) for c, q, s in zip(p, pad, shape))


def _inplane_dist(sl, p, zooms, axis) -> np.ndarray:
    g = np.ogrid[sl]
    d2 = 0.0
    for k in range(3):
        if k != axis:
            d2 = d2 + ((g[k] - p[k]) * zooms[k]) ** 2
    return np.sqrt(d2)


def _depth(inside: np.ndarray, sl, zooms, axis) -> np.ndarray:
    """mm from the log's surface in the cross-section, over the window *sl* (per slice of the filled log mask)."""
    m = np.moveaxis(np.asarray(inside[sl], bool), axis, 0)
    sp = [z for k, z in enumerate(zooms) if k != axis]
    out = np.zeros(m.shape, np.float32)
    for i in range(m.shape[0]):
        f = ndi.binary_fill_holes(m[i])
        out[i] = ndi.distance_transform_edt(np.pad(f, 1), sampling=sp)[1:-1, 1:-1]
    return np.moveaxis(out, 0, axis)


def _connected(cand: np.ndarray, seed: Tuple[int, ...]) -> np.ndarray:
    """The 26-connected piece of *cand* at *seed*, or at the candidate voxel nearest to it within SEED_VOX voxels."""
    if not cand.any():
        return cand
    if not cand[seed]:
        lo = [max(s - SEED_VOX, 0) for s in seed]
        sub = cand[tuple(slice(a, s + SEED_VOX + 1) for a, s in zip(lo, seed))]
        pts = np.argwhere(sub)
        if not len(pts):
            return np.zeros_like(cand)
        d = ((pts + lo - np.asarray(seed)) ** 2).sum(1)
        seed = tuple(int(v) for v in pts[int(np.argmin(d))] + lo)
    lab, _ = ndi.label(cand, np.ones((3, 3, 3), bool))
    return lab == lab[seed]


def fix_pin(out: np.ndarray, ct: np.ndarray, inside: np.ndarray, pin: dict, zooms: Sequence[float], axis: int,
            half: int, air: float, wood: float, thr: float) -> dict:
    """Correct the structure at one pin in place; what was done."""
    p = (int(pin["x"]), int(pin["y"]), int(pin["z"]))
    T = NAMES[pin["target"]]
    C = int(out[p])
    rec = {"id": pin["id"], "target": pin["target"], "label": int(C), "voxels": 0, "rule": ""}
    if C == T:
        rec["rule"] = "already"
        return rec
    den = max(wood - air, 1.0)
    loc_of = lambda sl: tuple(c - q.start for c, q in zip(p, sl))   # noqa: E731
    ins = lambda sl: np.asarray(inside[sl], bool)                     # noqa: E731
    if T == BARK and C == BACKGROUND:
        sl = _window(p, R_BARK_MM, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_BARK_MM
        mat = np.asarray(ct[sl], np.float32) > thr
        m = _connected(near & mat & (out[sl] == BACKGROUND), loc_of(sl))
        out[sl][m] = BARK
        rec.update(voxels=int(m.sum()), rule="the material piece at the pin (loose bark)")
        return rec
    if T == BARK or (T == WOOD and C == BARK):
        sl = _window(p, R_BARK_MM, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_BARK_MM
        dep = _depth(inside, sl, zooms, axis)
        dp = float(dep[loc_of(sl)])
        view = out[sl]
        mat = np.asarray(ct[sl], np.float32) > thr
        if T == BARK:
            m = near & (dep <= dp + MARGIN_MM) & np.isin(view, (WOOD, KNOT)) & mat
            rec["rule"] = "bark down to the pin"
        else:
            m = near & (dep >= max(dp - MARGIN_MM, 0.0)) & (view == BARK)
            rec["rule"] = "wood from the pin down"
        view[m] = T
        rec["voxels"] = int(m.sum())
        return rec
    radius = {INSECT: R_HOLE_MM, CRACK: R_CRACK_MM, ROT: R_ROT_MM}
    if T in radius and C in (CRACK, INSECT, ROT, BACKGROUND):
        r = radius[T]
        sl = _window(p, r, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= r
        # air at a crack pin may be the open mouth of a split, beyond the log's closed outline
        cand = near & (out[sl] == C) & (ins(sl) if C == BACKGROUND and T != CRACK else True)
        m = _connected(cand, loc_of(sl))
        out[sl][m] = T
        rec.update(voxels=int(m.sum()), rule="the defect piece at the pin")
        return rec
    if T in (INSECT, CRACK):
        r = radius[T]
        sl = _window(p, r, half if T == CRACK else min(half, 8), zooms, out.shape, axis)
        dist = _inplane_dist(sl, p, zooms, axis)
        near = dist <= r
        C3 = np.asarray(ct[sl], np.float32)
        view = out[sl]
        tissue = near & np.isin(view, (WOOD, KNOT, BARK)) & (C3 > thr)
        ref = float(np.median(C3[tissue])) if tissue.any() else wood
        dark = DARK_CRACK if T == CRACK else DARK
        cand = near & ((ref - C3) / den >= dark) & np.isin(view, (BACKGROUND, WOOD, BARK, KNOT)) & ins(sl)
        m = _connected(cand, loc_of(sl))
        if m.sum() > CAP_VOX:
            m &= dist <= R_CAP_MM
        if T == INSECT:
            # a small crack speck beside the pin is the hole the user means (DUB_14)
            sp = _connected(near & (view == CRACK), loc_of(sl))
            if 0 < sp.sum() <= SPECK_VOX:
                m |= sp
        view[m] = T
        rec.update(voxels=int(m.sum()), rule="the voxels darker than the tissue around the pin")
        return rec
    if T == ROT:
        sl = _window(p, R_ROT_MM, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_ROT_MM
        view = out[sl]
        dark = (wood - np.asarray(ct[sl], np.float32)) / den >= ROT_DARK
        cand = near & dark & np.isin(view, (WOOD, KNOT, CRACK, BACKGROUND)) & ins(sl)
        m = _connected(cand, loc_of(sl))
        if m.any():
            k = [max(int(round(CLOSE_MM / z)), 1) for z in zooms]
            g = np.ogrid[tuple(slice(-q, q + 1) for q in k)]
            ball = sum((gi * z / CLOSE_MM) ** 2 for gi, z in zip(g, zooms)) <= 1.0
            m = ndi.binary_closing(np.pad(m, max(k)), ball)[tuple(slice(max(k), -max(k)) for _ in range(3))] | m
            m &= near & np.isin(view, (WOOD, KNOT, CRACK, BACKGROUND)) & ins(sl)
        view[m] = ROT
        rec.update(voxels=int(m.sum()), rule="darker-than-wood tissue at the pin, closed")
        return rec
    if T == KNOT:
        sl = _window(p, R_KNOT_MM, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_KNOT_MM
        C3 = np.asarray(ct[sl], np.float32)
        loc = loc_of(sl)
        ref = float(np.median(C3[tuple(slice(max(c - 1, 0), c + 2) for c in loc)]))
        cand = near & (C3 >= ref - KNOT_TOL * den) & (out[sl] == WOOD)
        m = _connected(cand, loc)
        out[sl][m] = KNOT
        rec.update(voxels=int(m.sum()), rule="bright tissue at the pin")
        return rec
    if T == WOOD:
        if C == BACKGROUND:
            sl = _window(p, R_AIR_MM, min(half, 4), zooms, out.shape, axis)
            m = (_inplane_dist(sl, p, zooms, axis) <= R_AIR_MM) & (out[sl] == BACKGROUND) & ins(sl)
            out[sl][m] = WOOD
            rec.update(voxels=int(m.sum()), rule="the air at the pin (the user calls it wood)")
            return rec
        sl = _window(p, R_PIECE_MM, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_PIECE_MM
        view = out[sl]
        m = _connected(near & (view == C), loc_of(sl))
        mat = np.asarray(ct[sl], np.float32) > thr
        view[m & mat] = WOOD
        view[m & ~mat] = BACKGROUND
        rec.update(voxels=int(m.sum()), rule="the piece at the pin")
        return rec
    if T == BACKGROUND:
        sl = _window(p, R_AIR_MM, min(half, 4), zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_AIR_MM
        view = out[sl]
        m = near & (np.asarray(ct[sl], np.float32) <= thr + BG_TOL * (wood - thr)) \
            & np.isin(view, (WOOD, KNOT, BARK, ROT, CRACK, INSECT))
        view[m] = BACKGROUND
        rec.update(voxels=int(m.sum()), rule="air at the pin")
        return rec
    rec["rule"] = "no rule"
    return rec


def holds(labels: np.ndarray, pin: dict, axis: int) -> bool:
    """Whether the pin's class lies on its voxel or a neighbour in the cross-section."""
    p = [int(pin["x"]), int(pin["y"]), int(pin["z"])]
    sl = tuple(slice(p[k], p[k] + 1) if k == axis else slice(max(p[k] - 1, 0), p[k] + 2) for k in range(3))
    return bool((labels[sl] == NAMES[pin["target"]]).any())


def apply(labels: np.ndarray, ct: np.ndarray, inside: np.ndarray, pins: List[dict], zooms: Sequence[float],
          axis: int, half: int, air: float, wood: float, thr: float) -> Tuple[np.ndarray, List[dict]]:
    """The labels with every pin's correction (module doc), in the order the user made them; per pin what was done."""
    out = np.array(labels, np.uint8, copy=True)
    recs = []
    for pin in sorted(pins, key=lambda q: q.get("created_at", "")):
        recs.append(fix_pin(out, ct, inside, pin, tuple(float(z) for z in zooms), axis, half, air, wood, thr))
    for r, pin in zip(recs, sorted(pins, key=lambda q: q.get("created_at", ""))):
        r["after"] = int(out[int(pin["x"]), int(pin["y"]), int(pin["z"])])
        r["ok"] = holds(out, pin, axis)
        r["ok_by_rules"] = holds(labels, pin, axis)
    return out, recs
