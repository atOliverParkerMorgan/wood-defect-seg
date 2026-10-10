"""The bark/wood boundary of one cross-section: one depth per outline point, by dynamic programming.

The cost of putting the boundary at depth d is the wood-likeness of everything above d plus the
bark-likeness of everything below it. Neighbouring outline points may differ by at most
`max_jump` depth steps, including the last and the first point (the outline is closed).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

MAX_DEPTH_MM = 20.0
MIN_DEPTH_MM = 1.5        # thinner is the partial-volume rim of a bare surface, not bark
STEP_LIMIT_MM = 0.5
LAMBDA_MODEL = 0.2


def boundary_cost(p_bark: np.ndarray, valid: np.ndarray, dt_mm: float = 0.25, max_depth_mm: float = MAX_DEPTH_MM,
                  votes: Optional[np.ndarray] = None, lam: float = 0.0) -> np.ndarray:
    """N x K cost of a boundary at depth k * dt_mm, k = 0 .. max_depth_mm / dt_mm."""
    K = int(round(max_depth_mm / dt_mm)) + 1
    a = np.where(valid, 1.0 - p_bark, 0.0)
    b = np.where(valid, p_bark, 0.0)
    zero = np.zeros((a.shape[0], 1))
    cum_a = np.concatenate([zero, np.cumsum(a, axis=1)], axis=1)
    cum_b = np.concatenate([zero, np.cumsum(b, axis=1)], axis=1)
    C = cum_a[:, :K] + (cum_b[:, -1:] - cum_b[:, :K])
    if votes is not None and lam:
        cum_v = np.concatenate([zero, np.cumsum(np.asarray(votes, dtype=float), axis=1)], axis=1)
        k = np.arange(K)
        C = C + lam * (k[None, :] - cum_v[:, :K]) / np.maximum(k, 1)[None, :]
    return C


def _dp(C: np.ndarray, J: int, lengths: np.ndarray, start: Optional[np.ndarray] = None,
        jump: Optional[float] = None) -> np.ndarray:
    """Banded min-plus DP over B sequences at once. Rows at or past a sequence's length are padding:
    zero cost and no change of state. With *start*, the first state is fixed and the last state
    must lie within J of it (the closure of an outline). With *jump*, the path may also step from any
    depth straight to 0 or from 0 to any depth at that cost: bark ends abruptly where it fell off."""
    B, L, K = C.shape
    ks = np.arange(K)
    if jump is not None:
        jump = np.broadcast_to(np.asarray(jump, dtype=float), (B,))   # np.inf: this row never jumps
    if start is None:
        acc = C[:, 0, :].copy()
    else:
        acc = np.where(ks[None, :] == start[:, None], C[np.arange(B), 0, start][:, None], np.inf)
    back = np.zeros((L, B, K), dtype=np.int16)
    for s in range(1, L):
        best = acc.copy()
        arg = np.zeros((B, K), dtype=np.int16)
        for d in range(1, J + 1):                        # previous state = current state + d
            for dd in (d, -d):
                cand = np.full_like(acc, np.inf)
                if dd > 0:
                    cand[:, :K - dd] = acc[:, dd:]
                else:
                    cand[:, -dd:] = acc[:, :K + dd]
                better = cand < best
                best = np.where(better, cand, best)
                arg[better] = dd
        if jump is not None:
            to0 = acc.min(axis=1) + jump                    # any depth -> no bark (jump: per row)
            better = to0 < best[:, 0]
            best[better, 0] = to0[better]
            arg[better, 0] = acc.argmin(axis=1)[better]
            from0 = acc[:, :1] + jump[:, None]              # no bark -> any depth
            better = from0 < best
            better[:, 0] = False
            best = np.where(better, from0, best)
            arg = np.where(better, -ks[None, :], arg).astype(np.int16)
        pad = s >= lengths
        best[pad] = acc[pad]
        arg[pad] = 0
        acc = best + np.where(pad[:, None], 0.0, C[:, s, :])
        back[s] = arg
    if start is not None:
        band = np.abs(ks[None, :] - start[:, None]) <= J
        if jump is not None:
            via0 = (ks[None, :] == 0) | (start[:, None] == 0)
            acc = np.where(band, acc, np.where(via0, acc + jump[:, None], np.inf))
        else:
            acc = np.where(band, acc, np.inf)
    path = np.zeros((B, L), dtype=int)
    path[:, -1] = acc.argmin(axis=1)
    bi = np.arange(B)
    for s in range(L - 1, 0, -1):
        path[:, s - 1] = path[:, s] + back[s, bi, path[:, s]]
    return path


def solve_closed(C: np.ndarray, max_jump: int, prior: Optional[np.ndarray] = None, mu: float = 0.0,
                 dt_mm: float = 0.25, lengths: Optional[np.ndarray] = None,
                 jump_cost=None) -> np.ndarray:
    """Minimum-cost closed path of depth indices.

    The start state comes from a DP over the outline repeated three times (the state where the
    middle copy begins), then one loop is solved from that state with the closure enforced. *C* may
    carry a leading batch axis (B x N x K, result B x N); *lengths* gives each row's true length
    when outlines of different lengths are padded into one batch.
    """
    C = np.asarray(C, dtype=float)
    single = C.ndim == 2
    if single:
        C = C[None]
    B, N, K = C.shape
    lengths = np.full(B, N) if lengths is None else np.asarray(lengths, dtype=int)
    if prior is not None and mu:
        prior = np.broadcast_to(np.asarray(prior, dtype=float), (B, N))
        C = C + mu * np.abs(np.arange(K)[None, None, :] - prior[..., None]) * dt_mm
    J = int(max_jump)
    tripled = np.zeros((B, 3 * N, K))
    for b in range(B):
        n = lengths[b]
        tripled[b, :3 * n] = np.tile(C[b, :n], (3, 1))
    k0 = _dp(tripled, J, 3 * lengths, jump=jump_cost)[np.arange(B), lengths]
    path = _dp(C, J, lengths, start=k0, jump=jump_cost)
    return path[0] if single else path


def depths_mm(k: np.ndarray, dt_mm: float = 0.25) -> np.ndarray:
    """Depth indices to mm; a layer thinner than MIN_DEPTH_MM is no bark."""
    d = np.asarray(k, dtype=float) * dt_mm
    d[d < MIN_DEPTH_MM] = 0.0
    return d


def z_prior(angles: List[np.ndarray], depths: List[np.ndarray], half_window: int) -> List[np.ndarray]:
    """Per slice: the median, over slices within *half_window*, of their depths at this slice's angles."""
    out = []
    n = len(angles)
    order = [np.argsort(a) for a in angles]
    for i in range(n):
        vals = []
        for j in range(max(0, i - half_window), min(n, i + half_window + 1)):
            aj, dj = np.asarray(angles[j])[order[j]], np.asarray(depths[j])[order[j]]
            vals.append(np.interp(angles[i], aj, dj, period=2 * np.pi))
        out.append(np.median(vals, axis=0))
    return out
