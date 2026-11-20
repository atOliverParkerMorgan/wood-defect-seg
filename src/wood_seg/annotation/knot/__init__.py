"""Knot labels near the bark: false knot bands under the bark go, real branch stubs through it stay.

Physics and decisions (2026-10-11, docs/superpowers/specs/2026-10-11-knot-near-bark-design.md):

- a knot is a branch base: it comes from deep in the stem and runs outward, so a real knot voxel near
  the bark lies on a path through knot that keeps getting deeper, down to well below the bark. Many
  knots run tilted along the log, so the path is followed in 3-D, not along a ray in one slice;
- the models also call a thin bright band directly under the bark "knot" (10-20 % of the knot voxels
  on DUB_2/35/39/22). Such a band is a sheet parallel to the bark: from it, the only way down is
  sideways along the band to a knot. Sideways travel costs its full length, travel that gains depth is
  nearly free, so band voxels more than a few millimetres from a real knot fail;
- a stub that crosses the bark is Knot inside the bark layer only when it continues below the
  bark/wood boundary (the user's decision); bright bark the models call knot has no such continuation.
  A stub is the knot running outward, so it is followed outward only, from D_STUB_MM deep through the
  boundary into the bark, at most about 25 degrees off the depth direction. Bright bark beside a real stub,
  or over a band that touches one (DUB_18/22/40), is not part of it. A stub that tilts along the log is
  followed only over its own crossing (a 26-neighbour step along the log and outward is 34 degrees off);
  the user asked for less bark taken as knot (2026-10-13);
- where a real knot crosses the band, the band beside it is not the knot: within Z_BAND_MM of the bark a knot voxel
  must be reached from the knot below the zone with at most ZONE_COST_MM of sideways travel, counted as the part of
  each step across the depth direction in the slice plus the part along the log that rising does not explain (a knot
  may run up to ZONE_TILT degrees off the depth direction along the log; a band runs along the surface both ways).
  The 6 mm budget from D_KEEP_MM alone kept the stripe up to 6 mm on each side of every knot, and rising through the
  band's own 3-4 mm thickness paid for more; on DUB_2, with knots every few cm along the log, that kept long stretches
  of the stripe and made knots flare along it (review 2, 2026-10-25);
- the bright ring under the bark the bands come from is up to 7 mm thick where the boundary undulates; a
  band takes the knot below it that is not deep, down to RIM_MM. A separate knot 4-12 mm under the bark
  that touches no band stays (dub_37: compact knots whose deep end lies outside the part);
- a compact piece a few millimetres across under the bark can be a real small knot: oak grows epicormic
  shoots from buds near the surface, and their thin bud traces inward are invisible here. Bands are
  sheets tens to hundreds of millimetres long (DUB_2, DUB_35, DUB_39), so only pieces larger than
  SMALL_MM go;
- depth is measured below the bark (or the log's envelope where there is none). Air inside the log
  (cracks, cavities, coded OUTSIDE in the layer) does not count: the envelope closes and fills it.

The step itself is in this module; the package also holds `commands` (`wood-seg annotate knot ...`), `render`
(the review images) and `review` (the user's per-log apply/leave). The old module names `annotation.knot_commands`,
`knot_render` and `knot_review` still import, as the same modules.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.bark.layer import BARK, OUTSIDE, UNTOUCHED, WOOD
from wood_seg.annotation.bark.pipeline import slice_of
from wood_seg.annotation.bark.surface import _envelope
from wood_seg.annotation.volumes import LABEL_WOOD

KNOT = 2
PARAMS: Dict[str, float] = {
    "Z_BAND_MM": 4.0,     # knot this close under the bark is a band candidate
    "RIM_MM": 8.0,        # a removed band takes knot below it that is not deep, down to this (the ring is up to 7 mm)
    "D_KEEP_MM": 10.0,    # a real knot reaches this deep below the bark
    "D_STUB_MM": 6.0,     # a stub in the bark continues at least this deep below it
    "OUTWARD": 0.9,       # a stub runs straight outward from D_STUB_MM: depth lost per mm of path, at least
    "COST_MM": 6.0,       # sideways travel (mm not spent getting deeper) allowed on the way down
    "SMALL_MM": 12.0,     # a failing piece no larger than this along and across the log stays Knot
    "TOL_MM": 0.5,        # a step may get this much shallower (depth noise)
    "CLOSE_MM": 5.0,      # envelope closing: bridges crack mouths and rind fissures
    "ZONE_COST_MM": 3.0,  # sideways travel allowed inside the band zone, from the knot below it
    "ZONE_TILT": 60.0,    # degrees a knot may run along the log off the depth direction there
    # round 5 (2026-11-14, DUB_40 #97 "knot is in small noise around bark ... fix this systematically"): a failing
    # piece the SMALL_MM rule kept is a speck, Wood, when its whole knot piece is under SPECK_MM3 or never deeper than
    # SPECK_DEPTH_MM below the bark/wood boundary, and it lies within SPECK_EDGE_MM of that boundary
    "SPECK_MM3": 50.0,
    "SPECK_DEPTH_MM": 8.0,
    "SPECK_EDGE_MM": 4.0,
}
# 13 of the 26 neighbours; each pair is visited once and given edges both ways
_HALF26 = [(dz, dr, dc) for dz in (0, 1) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dz, dr, dc) > (0, 0, 0)]


def signed_depth(layer2d: np.ndarray, sp: Sequence[float], close_mm: float = PARAMS["CLOSE_MM"]) -> np.ndarray:
    """mm below the bark/wood boundary (or the bare surface): > 0 in the wood, <= 0 in bark and air."""
    sp = np.asarray(sp, float)
    inner = _envelope(layer2d != OUTSIDE, sp, close_mm) & (layer2d != BARK)
    return np.where(inner, ndi.distance_transform_edt(inner, sampling=sp),
                    -ndi.distance_transform_edt(~inner, sampling=sp)).astype(np.float32)


def _collect(labels, layer, axis, sp2, params):
    """Knot voxels from the air down to just below D_KEEP_MM: linear index in (slice, row, col) order,
    depth, in the bark layer, band candidate, rim candidate (below the band zone, above RIM_MM)."""
    H, W = slice_of(labels, axis, 0).shape
    lins, depths, bark, zone, rim = [], [], [], [], []
    top = max(params["D_KEEP_MM"], params["RIM_MM"]) + 2.0
    for z in range(labels.shape[axis]):
        L = slice_of(layer, axis, z)
        K = slice_of(labels, axis, z) == KNOT
        if not K.any() or (L == UNTOUCHED).all() or not (L == WOOD).any():
            continue
        s = signed_depth(L, sp2, params["CLOSE_MM"])
        sel = K & (s <= top) & (L != UNTOUCHED)
        if not sel.any():
            continue
        b = L == BARK
        dist = ndi.distance_transform_edt(~b, sampling=sp2) if b.any() else np.full(b.shape, np.inf)
        r, c = np.nonzero(sel)
        lins.append((np.int64(z) * H + r) * W + c)
        depths.append(s[r, c])
        bark.append(b[r, c])
        wood = (L[r, c] == WOOD) & (s[r, c] > 0)
        zone.append(wood & (s[r, c] <= params["Z_BAND_MM"]) & (dist[r, c] <= params["Z_BAND_MM"] + 1.0))
        rim.append(wood & (s[r, c] > params["Z_BAND_MM"]) & (s[r, c] <= params["RIM_MM"])
                   & (dist[r, c] <= params["RIM_MM"] + 1.0))
    if not lins:
        e = np.zeros(0, bool)
        return (np.zeros(0, np.int64), np.zeros(0, np.float32), e, e, e, (H, W))
    return (np.concatenate(lins), np.concatenate(depths), np.concatenate(bark), np.concatenate(zone),
            np.concatenate(rim), (H, W))


def _pairs(lin, shape2d, spacing3):
    """Neighbouring voxels among *lin* (sorted): index arrays a, b, their distance in mm and its part within
    the slice, per offset."""
    H, W = shape2d
    n = len(lin)
    r, c = (lin // W) % H, lin % W
    out = []
    for dz, dr, dc in _HALF26:
        nb = lin + (dz * H + dr) * W + dc
        j = np.clip(np.searchsorted(lin, nb), 0, max(n - 1, 0))
        hit = (r + dr >= 0) & (r + dr < H) & (c + dc >= 0) & (c + dc < W) & (lin[j] == nb)
        inplane = float(np.hypot(dr * spacing3[1], dc * spacing3[2]))
        length = float(np.hypot(dz * spacing3[0], inplane))
        out.append((np.nonzero(hit)[0], j[hit], length, inplane))
    return out


def _reach(s, seed, pairs, params) -> np.ndarray:
    """Voxels joined to a seed by a path through the voxels whose sideways cost stays within COST_MM.

    Searched from the seeds outward: a step u -> v is allowed when v is at most TOL_MM deeper than u
    and costs its length minus the depth it gives up.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    n = len(s)
    if n == 0 or not seed.any():
        return np.zeros(n, bool)
    src, dst, wt = [], [], []
    for a, b, length, _ in pairs:
        for u, v in ((a, b), (b, a)):
            ok = s[v] <= s[u] + params["TOL_MM"]
            gain = np.clip(s[u][ok] - s[v][ok], 0.0, None)
            src.append(u[ok])
            dst.append(v[ok])
            wt.append(np.maximum(length - gain, 0.02 * length))
    seeds = np.nonzero(seed)[0]
    src.append(np.full(len(seeds), n))
    dst.append(seeds)
    wt.append(np.full(len(seeds), 1e-6))
    G = csr_matrix((np.concatenate(wt), (np.concatenate(src), np.concatenate(dst))), shape=(n + 1, n + 1))
    d = dijkstra(G, directed=True, indices=n, limit=params["COST_MM"] + 1e-3)
    return np.isfinite(d[:n]) & (d[:n] <= params["COST_MM"])


def _cross(s, seed, pairs, params) -> np.ndarray:
    """Voxels joined to a seed by a path whose sideways travel stays within ZONE_COST_MM: per step the part across
    the depth direction in the slice plane, plus the part along the log beyond tan(ZONE_TILT) times the depth gained.
    Depth gained earns nothing in the slice plane, so a band cannot pay for travel by rising through its thickness."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    n = len(s)
    if n == 0 or not seed.any():
        return np.zeros(n, bool)
    tilt = float(np.tan(np.radians(params["ZONE_TILT"])))
    src, dst, wt = [], [], []
    for a, b, length, inplane in pairs:
        along = float(np.sqrt(max(length ** 2 - inplane ** 2, 0.0)))
        for u, v in ((a, b), (b, a)):
            ok = s[v] <= s[u] + params["TOL_MM"]
            gain = np.clip(s[u][ok] - s[v][ok], 0.0, None)
            side = np.sqrt(np.clip(inplane ** 2 - gain ** 2, 0.0, None)) + np.clip(along - tilt * gain, 0.0, None)
            src.append(u[ok])
            dst.append(v[ok])
            wt.append(np.maximum(side, 0.02 * length))
    seeds = np.nonzero(seed)[0]
    src.append(np.full(len(seeds), n))
    dst.append(seeds)
    wt.append(np.full(len(seeds), 1e-6))
    G = csr_matrix((np.concatenate(wt), (np.concatenate(src), np.concatenate(dst))), shape=(n + 1, n + 1))
    d = dijkstra(G, directed=True, indices=n, limit=params["ZONE_COST_MM"] + 1e-3)
    return np.isfinite(d[:n]) & (d[:n] <= params["ZONE_COST_MM"])


def _outward(s, start, pairs, ratio) -> np.ndarray:
    """Voxels reached from *start* by steps that each lose at least *ratio* mm of depth per mm moved: a stub goes
    straight out over the knot's crossing and does not spread sideways or along the log."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order

    n = len(s)
    if n == 0 or not start.any():
        return np.zeros(n, bool)
    src, dst = [], []
    for a, b, length, _ in pairs:
        for u, v in ((a, b), (b, a)):
            ok = s[u] - s[v] >= ratio * length
            src.append(u[ok])
            dst.append(v[ok])
    seeds = np.nonzero(start)[0]
    src.append(np.full(len(seeds), n))
    dst.append(seeds)
    G = csr_matrix((np.ones(sum(len(x) for x in src), np.int8), (np.concatenate(src), np.concatenate(dst))),
                   shape=(n + 1, n + 1))
    hit = np.zeros(n + 1, bool)
    hit[breadth_first_order(G, n, directed=True, return_predecessors=False)] = True
    return hit[:n]


def _grow(start, allowed, pairs) -> np.ndarray:
    """Voxels of *allowed* connected to *start* through *allowed* voxels."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(start)
    if not start.any():
        return np.zeros(n, bool)
    sel = start | allowed
    a = np.concatenate([p[0] for p in pairs])
    b = np.concatenate([p[1] for p in pairs])
    keep = sel[a] & sel[b]
    _, comp = connected_components(csr_matrix((np.ones(int(keep.sum()), np.int8), (a[keep], b[keep])), shape=(n, n)),
                                   directed=False)
    hit = np.zeros(comp.max() + 1, bool)
    hit[comp[start]] = True
    return allowed & hit[comp]


def _pieces(n: int, pairs) -> np.ndarray:
    """The connected piece of each of the *n* collected knot voxels (an index per voxel)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    if n == 0:
        return np.zeros(0, int)
    a = np.concatenate([p[0] for p in pairs])
    b = np.concatenate([p[1] for p in pairs])
    _, comp = connected_components(csr_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    return comp


def _small_pieces(lin, sel, pairs, shape2d, spacing3, small_mm) -> np.ndarray:
    """Of the selected voxels, those in connected pieces no larger than *small_mm* along and across the log."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(lin)
    if not sel.any():
        return np.zeros(n, bool)
    a = np.concatenate([p[0] for p in pairs])
    b = np.concatenate([p[1] for p in pairs])
    keep = sel[a] & sel[b]
    G = csr_matrix((np.ones(int(keep.sum()), np.int8), (a[keep], b[keep])), shape=(n, n))
    _, comp = connected_components(G, directed=False)
    H, W = shape2d
    coords = np.stack([lin // (H * W), (lin // W) % H, lin % W], 1)[sel] * np.asarray(spacing3, float)
    cs = comp[sel]
    ext = np.zeros(len(cs))
    for k in range(3):
        lo = np.full(comp.max() + 1, np.inf)
        hi = np.full(comp.max() + 1, -np.inf)
        np.minimum.at(lo, cs, coords[:, k])
        np.maximum.at(hi, cs, coords[:, k])
        ext = np.maximum(ext, (hi - lo)[cs] + spacing3[k])
    out = np.zeros(n, bool)
    out[np.nonzero(sel)[0][ext <= small_mm]] = True
    return out


def _index(lin, shape2d, axis):
    H, W = shape2d
    other = [k for k in range(3) if k != axis]
    idx = [None] * 3
    idx[axis], idx[other[0]], idx[other[1]] = lin // (H * W), (lin // W) % H, lin % W
    return tuple(idx)


def near_bark(labels: np.ndarray, layer: np.ndarray, axis: int, spacing: Sequence[float],
              protect: Optional[np.ndarray] = None, params: Dict[str, float] = PARAMS
              ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Labels with the knot bands under the bark turned into Healthy wood, the stub mask (Knot voxels in
    the bark layer that keep their label), and voxel counts. *protect*: the user's knot keeps, which are
    never bands and always stubs."""
    if labels.shape != layer.shape:
        raise ValueError(f"labels {labels.shape} and bark layer {layer.shape} differ")
    sp2 = tuple(float(z) for k, z in enumerate(spacing) if k != axis)
    spacing3 = (float(spacing[axis]),) + sp2
    lin, s, bark, zone, rim, shape2d = _collect(labels, layer, axis, sp2, params)
    idx = _index(lin, shape2d, axis)
    prot = protect[idx] if protect is not None and len(lin) else np.zeros(len(lin), bool)
    pairs = _pairs(lin, shape2d, spacing3)
    deep = _reach(s, s >= params["D_KEEP_MM"], pairs, params)
    # in the band zone only the knot's own crossing: reached from the knot below the zone with little sideways travel
    upper = s <= params["Z_BAND_MM"]
    deep &= ~upper | _cross(s, deep & ~upper, pairs, params)
    failing = zone & ~deep & ~prot
    band = failing & ~_small_pieces(lin, failing, pairs, shape2d, spacing3, params["SMALL_MM"])
    band |= _grow(band, rim & ~deep & ~prot, pairs)
    speck = np.zeros(len(lin), bool)
    if "SPECK_MM3" in params and (failing & ~band).any():
        comp = _pieces(len(lin), pairs)
        n = comp.max() + 1
        vol = np.bincount(comp, minlength=n) * float(np.prod(spacing3))
        dmax = np.full(n, -np.inf)
        np.maximum.at(dmax, comp, s)
        dmin = np.full(n, np.inf)
        np.minimum.at(dmin, comp, s)
        sel = (vol < params["SPECK_MM3"]) | (dmax < params["SPECK_DEPTH_MM"])
        sel &= dmin <= params["SPECK_EDGE_MM"]
        kept = np.zeros(n, bool)
        kept[comp[failing & ~band]] = True               # a piece the SMALL_MM rule kept
        # all of the piece that is not deep, not the user's and in the wood: a speck reaching below the zone goes whole
        speck = sel[comp] & kept[comp] & ~deep & ~prot & ~bark & (s > 0) & ~band
        band |= speck
    stub_sel = bark & (_outward(s, s >= params["D_STUB_MM"], pairs, params["OUTWARD"]) | prot)
    out = labels.copy()
    stub = np.zeros(labels.shape, bool)
    if len(lin):
        out[tuple(i[band] for i in idx)] = LABEL_WOOD
        stub[tuple(i[stub_sel] for i in idx)] = True
    stats = {"band_candidates": int(zone.sum()), "band": int((band & ~speck).sum()), "speck": int(speck.sum()),
             "small_kept": int((failing & ~band).sum()),
             "in_bark": int(bark.sum()),
             "stub": int(stub_sel.sum()), "protected": int(prot.sum())}
    return out, stub, stats


def revision(layer_path: Path, params: Dict[str, float] = PARAMS) -> str:
    """What a knot review decision was made on: the thresholds and the log's bark layer."""
    h = hashlib.sha1(json.dumps(params, sort_keys=True).encode())
    h.update(hashlib.sha1(Path(layer_path).read_bytes()).digest())
    return h.hexdigest()[:12]
