"""One log: three candidate bark/wood boundaries on every slice, and the sectors where they disagree.

A: all features plus the weak model term. B: all features, no model term. C: grey level only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from wood_seg.annotation.bark import score, solve, surface

CANDIDATES = ("A", "B", "C")
DT_MM = 0.25
STEP_MM = 0.5
BATCH = 32
JUMP_COST = None        # cost of bark ending abruptly (None: depth changes gradually only)
SURFACE_MM = 0.5        # samples this close to the outline are part air: no evidence either way
POOL_PER_CLASS = 20_000


@dataclass
class BarkResult:
    slices: np.ndarray                  # K slice indices along the log axis
    offsets: np.ndarray                 # K + 1; rows of slice i are offsets[i]:offsets[i+1]
    outline: np.ndarray                 # M x 2 (row, col) voxel coordinates
    normal: np.ndarray                  # M x 2 unit inward normals (mm space)
    angle: np.ndarray                   # M polar angles around the slice's log centroid
    depth: Dict[str, np.ndarray]        # candidate -> M depths in mm
    axis: int
    spacing: Tuple[float, float, float]
    pooled: bool

    def part(self, i: int) -> slice:
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, slices=self.slices, offsets=self.offsets, outline=self.outline,
                            normal=self.normal, angle=self.angle, axis=self.axis,
                            spacing=np.asarray(self.spacing), pooled=self.pooled,
                            **{f"depth_{c}": d for c, d in self.depth.items()})
        return path

    @classmethod
    def load(cls, path) -> "BarkResult":
        z = np.load(path)
        depth = {k[len("depth_"):]: z[k] for k in z.files if k.startswith("depth_")}
        return cls(z["slices"], z["offsets"], z["outline"], z["normal"], z["angle"], depth, int(z["axis"]),
                   tuple(float(s) for s in z["spacing"]), bool(z["pooled"]))


def slice_of(vol: np.ndarray, axis: int, z: int) -> np.ndarray:
    """Slice z along *axis* as a view. `np.take` copies a whole Fortran-ordered NIfTI volume per
    call (11 s for a 512 x 512 x 1811 log)."""
    idx = [slice(None)] * vol.ndim
    idx[axis] = int(z)
    return vol[tuple(idx)]


def _inplane(spacing, axis) -> Tuple[float, float]:
    return tuple(float(s) for i, s in enumerate(spacing) if i != axis)


def _slice_data(ct, voters, axis, z, thr, sp):
    """Geometry, profiles and the both-voters-say-Bark mask of one slice; None if it has no log."""
    sl = slice_of(ct, axis, z)
    g = surface.slice_geometry(sl, thr, sp, step_mm=STEP_MM)
    if g is None:
        return None
    P, valid = surface.profiles(sl, g, sp, dt_mm=DT_MM)
    valid[:, :int(round(SURFACE_MM / DT_MM))] = False
    solid, _ = surface.profiles(g.material.astype(np.float32), g, sp, dt_mm=DT_MM, order=0)
    valid &= solid > 0.5                     # air inside the envelope (fissures, cracks): no evidence
    rings = surface.ring_profiles(sl, g, sp, dt_mm=DT_MM)
    votes = np.ones_like(valid)
    any_bark = np.zeros_like(valid)
    for v in voters:
        lab, _ = surface.profiles(slice_of(v, axis, z), g, sp, dt_mm=DT_MM, order=0)
        votes &= np.rint(lab) == 4
        any_bark |= np.rint(lab) == 4
    t = np.arange(P.shape[1]) * DT_MM
    bare = ~any_bark[:, t <= score.BARE_MM[1]].any(axis=1)
    return g, P, valid, votes, rings, bare


def _angles(g: surface.SliceGeometry, sp) -> np.ndarray:
    rc = np.argwhere(g.log) * sp
    cy, cx = rc.mean(axis=0)
    pts = g.outline * sp
    return (np.arctan2(pts[:, 0] - cy, pts[:, 1] - cx) % (2 * np.pi)).astype(np.float32)


def _examples(ct, voters, axis, zs, thr, sp, case, seed=0):
    """Wood statistics and (X, y) from every given slice, capped per slice to bound memory."""
    rng = np.random.default_rng(seed)
    wood_vals = []
    for z in zs:
        d = _slice_data(ct, voters, axis, z, thr, sp)
        if d is None:
            continue
        _, P, valid, _, _, _ = d
        t = np.arange(P.shape[1]) * DT_MM
        sel = (t >= score.WOOD_MM[0]) & (t <= score.WOOD_MM[1])
        v = P[:, sel][valid[:, sel]]
        wood_vals.append(v[:: max(len(v) // 5000, 1)])
    if not wood_vals:
        raise ValueError(f"{case}: no slice with a log in the processed range")
    v = np.concatenate(wood_vals)
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    stats = (float(med), float(max(q75 - q25, 1e-6)))
    cap = max(int(math.ceil(2 * 200_000 / max(len(zs), 1))), 200)
    Xs, ys = [], []
    for z in zs:
        d = _slice_data(ct, voters, axis, z, thr, sp)
        if d is None:
            continue
        _, P, valid, votes, rings, bare = d
        X, y = score.examples(score.features(P, valid, *stats, STEP_MM, DT_MM, rings), valid, votes, DT_MM,
                              bare_rows=bare)
        for c in np.unique(y):                      # every example class (bark, wood, outer wood)
            idx = np.flatnonzero(y == c)
            if idx.size > cap:
                idx = rng.choice(idx, cap, replace=False)
            Xs.append(X[idx])
            ys.append(y[idx])
    return stats, np.concatenate(Xs), np.concatenate(ys)


def _costs(d, stats, full: score.Scorer, grey: score.Scorer) -> np.ndarray:
    g, P, valid, votes, rings, _ = d
    F = score.features(P, valid, *stats, STEP_MM, DT_MM, rings)
    p_full, p_grey = full.predict(F), grey.predict(F)
    return np.stack([solve.boundary_cost(p_full, valid, DT_MM, votes=votes, lam=solve.LAMBDA_MODEL),
                     solve.boundary_cost(p_full, valid, DT_MM),
                     solve.boundary_cost(p_grey, valid, DT_MM)])


def _batches(zs: List[int]) -> Iterator[List[int]]:
    for i in range(0, len(zs), BATCH):
        yield zs[i:i + BATCH]


def _solve_pass(ct, voters, axis, zs, thr, sp, stats, scorers, priors: Optional[Dict[int, np.ndarray]]):
    """{z: (geometry, 3 x N depth indices)} for every slice with a log."""
    jump = int(round(solve.STEP_LIMIT_MM / DT_MM))
    out = {}
    for batch in _batches(zs):
        geoms, costs, prior = [], [], []
        for z in batch:
            d = _slice_data(ct, voters, axis, z, thr, sp)
            if d is None:
                continue
            geoms.append((z, d[0]))
            costs.append(_costs(d, stats, *scorers))
            if priors is not None:
                prior.append(priors[z])
        if not costs:
            continue
        n_max = max(c.shape[1] for c in costs)
        K = costs[0].shape[2]
        C = np.zeros((3 * len(costs), n_max, K))
        P = np.zeros((3 * len(costs), n_max))
        lengths = np.zeros(3 * len(costs), dtype=int)
        for i, c in enumerate(costs):
            n = c.shape[1]
            C[3 * i:3 * i + 3, :n] = c
            lengths[3 * i:3 * i + 3] = n
            if priors is not None:
                P[3 * i:3 * i + 3, :n] = prior[i]
        k = solve.solve_closed(C, jump, prior=P if priors is not None else None, mu=1.0 if priors is not None else 0.0,
                               dt_mm=DT_MM, lengths=lengths, jump_cost=JUMP_COST)
        for i, (z, g) in enumerate(geoms):
            n = lengths[3 * i]
            out[z] = (g, k[3 * i:3 * i + 3, :n])
    return out


def run_log(ct: np.ndarray, axis: int, spacing: Tuple[float, float, float], voters: List[np.ndarray],
            start: int = 0, end: Optional[int] = None, pool: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            case: str = "", example_stride: int = 4) -> Tuple[BarkResult, Tuple[np.ndarray, np.ndarray]]:
    """Candidate boundaries A/B/C on every slice of [start, end), and this log's own examples."""
    end = ct.shape[axis] if end is None else end
    sp = _inplane(spacing, axis)
    thr = surface.air_threshold(ct)
    if thr is None:
        raise ValueError(f"{case}: constant CT volume")
    zs = list(range(start, end))
    stats, X, y = _examples(ct, voters, axis, zs[::example_stride], thr, sp, case)
    full = score.fit_scorer(X, y, (0, 1, 2), pool=pool, case=case)
    grey = score.fit_scorer(X, y, (0,), pool=pool, case=case)

    first = _solve_pass(ct, voters, axis, zs, thr, sp, stats, (full, grey), None)
    done = [z for z in zs if z in first]
    angles = {z: _angles(first[z][0], sp) for z in done}
    w = max(int(round(2.0 / spacing[axis])), 1)
    priors = {z: np.zeros((3, len(angles[z]))) for z in done}
    for c in range(3):
        pr = solve.z_prior([angles[z] for z in done], [solve.depths_mm(first[z][1][c], DT_MM) for z in done], w)
        for z, p in zip(done, pr):
            priors[z][c] = p / DT_MM
    second = _solve_pass(ct, voters, axis, done, thr, sp, stats, (full, grey), priors)

    done = [z for z in done if z in second]
    offsets = np.r_[0, np.cumsum([len(second[z][0].outline) for z in done])].astype(int)
    depth = {c: np.concatenate([solve.depths_mm(second[z][1][i], DT_MM) for z in done]).astype(np.float32)
             if done else np.zeros(0, np.float32) for i, c in enumerate(CANDIDATES)}
    cat = lambda f, w=2: (np.concatenate([f(z) for z in done]).astype(np.float32)  # noqa: E731
                          if done else np.zeros((0, w) if w else 0, np.float32))
    res = BarkResult(np.array(done, dtype=int), offsets, cat(lambda z: second[z][0].outline),
                     cat(lambda z: second[z][0].normals), cat(lambda z: angles[z], 0), depth, int(axis),
                     tuple(float(s) for s in spacing), full.pooled)
    keep_X, keep_y = score._subsample(X, y, POOL_PER_CLASS, 0)
    return res, (keep_X, keep_y)


def point_sectors(result: BarkResult) -> Tuple[np.ndarray, np.ndarray]:
    """Per outline point: its 45-degree angle bin and its 100 mm bin along the log."""
    counts = np.diff(result.offsets)
    z_mm = np.repeat(result.slices, counts) * result.spacing[result.axis]
    return (np.degrees(result.angle) % 360 // 45).astype(int), (z_mm // 100).astype(int)


def sector_id(case: str, a: int, z: int) -> str:
    return f"{case}:a{a}:z{z}"


def sectors(result: BarkResult, case: str, dispute_mm: float = 2.0, dispute_frac: float = 0.2) -> List[dict]:
    """45-degree x 100 mm sectors; disputed when the candidates disagree on many of its points."""
    ai, zi = point_sectors(result)
    D = np.stack([result.depth[c] for c in CANDIDATES])
    out = []
    for a, zz in sorted(set(zip(ai.tolist(), zi.tolist())), key=lambda t: (t[1], t[0])):
        idx = np.flatnonzero((ai == a) & (zi == zz))
        if not idx.size:
            continue
        d = D[:, idx]
        spread = d.max(axis=0) - d.min(axis=0)
        disagree = float(np.mean(spread > dispute_mm))
        options = ["A"]
        for ci, c in enumerate(CANDIDATES[1:], start=1):
            same = any(np.mean(np.abs(d[ci] - d[CANDIDATES.index(o)]) <= dispute_mm) >= 0.8 for o in options)
            if not same:
                options.append(c)
        out.append({"id": sector_id(case, a, zz), "case": case, "a": int(a), "z": int(zz), "n_points": int(idx.size),
                    "disagree": round(disagree, 4), "disputed": bool(disagree > dispute_frac and len(options) > 1),
                    "options": options})
    return out


def bark_mask(ct: np.ndarray, result: BarkResult, depth: np.ndarray, case: str = "") -> np.ndarray:
    """The bark layer for per-point *depth* (mm): `surface.layer_mask` on every processed slice.

    The slice geometry is recomputed from the CT; it must reproduce the saved outline, otherwise the
    boundary file was made from another volume.
    """
    sp = _inplane(result.spacing, result.axis)
    thr = surface.air_threshold(ct)
    out = np.zeros(ct.shape, dtype=bool)
    for i, z in enumerate(result.slices):
        g = surface.slice_geometry(slice_of(ct, result.axis, z), thr, sp, step_mm=STEP_MM)
        part = result.part(i)
        if g is None or len(g.outline) != part.stop - part.start:
            raise ValueError(f"{case}: slice {int(z)} no longer matches boundary.npz; rerun `annotate bark`")
        idx = [slice(None)] * 3
        idx[result.axis] = int(z)
        out[tuple(idx)] = surface.layer_mask(g, depth[part], sp)
    return out
