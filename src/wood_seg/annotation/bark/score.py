"""Bark-vs-wood probability for every profile sample, learned per log from that log's own examples.

Wood examples come from 20-30 mm below the surface (deeper than any bark); bark examples from the
outermost 1.5 mm where both voters say Bark. Depth is not a feature: the examples are chosen by
depth, so a classifier given it would learn nothing else.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage

FEATURES = ("grey", "rough", "rings")
MIN_BARK_EXAMPLES = 5000
WOOD_MM = (20.0, 30.0)
BARK_MM = 1.5
VOTE_MM = 2.0
INNER_MIN_P = 0.2          # inner-bark examples a first model calls wood (p_bark below this) are dropped
BARK_DEEP_MAX_MM = 12.0    # bark examples never deeper (guards models that call a sapwood band bark)
WOOD, BARK, OUTER, INNER = 0, 1, 2, 3   # INNER: bark deeper than 1.5 mm (brighter than the skin)   # example classes; OUTER = outer wood on bare stretches (its own class:
                              # one Gaussian cannot cover bright heartwood and a dark sapwood band)
BARE_MM = (0.5, 10.0)     # outer wood where no voter sees bark: wood examples too
VAR_SMOOTHING = 0.01       # chosen on the 21 annotated parts (0.01 vs 0.2: Dice vs CVAT 0.594 vs 0.591)


def _odd(n: float) -> int:
    n = max(int(round(n)), 1)
    return n if n % 2 else n + 1


def wood_stats(P: np.ndarray, valid: np.ndarray, dt_mm: float = 0.25) -> Tuple[float, float]:
    """Median and IQR of the valid samples 20-30 mm deep."""
    t = np.arange(P.shape[1]) * dt_mm
    v = P[:, (t >= WOOD_MM[0]) & (t <= WOOD_MM[1])][valid[:, (t >= WOOD_MM[0]) & (t <= WOOD_MM[1])]]
    if v.size == 0:
        raise ValueError("no valid samples 20-30 mm deep")
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return float(med), float(max(q75 - q25, 1e-6))


def features(P: np.ndarray, valid: np.ndarray, wood_median: float, wood_iqr: float, step_mm: float = 0.5,
             dt_mm: float = 0.25, rings: Optional[np.ndarray] = None) -> np.ndarray:
    """N x T x 3: grey level, local roughness, ring coherence (all relative to the log's wood).

    *rings* is `surface.ring_profiles` of the slice; without it ring coherence is estimated from the
    profiles alone, which only works when the outline is smooth (synthetic profiles)."""
    P = (np.asarray(P, dtype=np.float64) - wood_median) / wood_iqr
    modes = ["wrap", "nearest"]                                    # the outline is closed
    # Roughness along the outline only: a window that also spans depth would see the bark/wood
    # boundary itself (a step parallel to the surface) as rough and push the boundary deeper.
    w = _odd(1.5 / step_mm)
    m1 = ndimage.uniform_filter1d(P, w, axis=0, mode="wrap")
    m2 = ndimage.uniform_filter1d(P * P, w, axis=0, mode="wrap")
    rough = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    if rings is None:
        ring_win = (_odd(2.0 / step_mm), _odd(2.0 / dt_mm))
        dt = np.diff(P, axis=1, append=P[:, -1:])
        ds = np.roll(P, -1, axis=0) - P
        e_t = ndimage.uniform_filter(dt * dt, ring_win, mode=modes)
        e_s = ndimage.uniform_filter(ds * ds, ring_win, mode=modes)
        rings = np.log((e_t + 1e-4) / (e_s + 1e-4))
    return np.stack([P, rough, rings], axis=-1).astype(np.float32)


def examples(feats: np.ndarray, valid: np.ndarray, bark_votes: np.ndarray, dt_mm: float = 0.25,
             bare_rows: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(X, y): wood = valid samples 20-30 mm deep; bark = valid samples on outline points whose first
    2 mm both voters label Bark, down to 1 mm above the end of that voted bark (at least 1.5 mm, at
    most BARK_DEEP_MAX_MM).

    *bare_rows* marks outline points where no voter sees bark in the outer 10 mm: their samples
    0.5-10 mm deep are wood too. Without them the classifier knows only heartwood, and an outer
    sapwood band, darker than heartwood, reads as bark on every bare stretch of the log.
    """
    t = np.arange(feats.shape[1]) * dt_mm
    wood = valid & ((t >= WOOD_MM[0]) & (t <= WOOD_MM[1]))[None, :]
    outer = np.zeros_like(wood)
    if bare_rows is not None:
        sel = (t >= BARE_MM[0]) & (t <= BARE_MM[1])
        outer = valid & np.asarray(bare_rows, dtype=bool)[:, None] & sel[None, :] & ~wood
    votes = np.asarray(bark_votes, dtype=bool)
    rows = votes[:, t <= VOTE_MM + 1e-9].all(axis=1)
    # Bark examples cover the whole voted bark, not just its rough outer skin: the inner bark is
    # brighter (on real logs grey rises through the bark to the wood level, while roughness and
    # ring evidence stay flat), and examples from 1.5 mm alone put the boundary half-way down it.
    first_off = np.where(votes.all(axis=1), votes.shape[1], np.argmin(votes, axis=1))
    run_mm = first_off * dt_mm
    stop = np.clip(run_mm - 1.0, BARK_MM, BARK_DEEP_MAX_MM)
    voted = valid & rows[:, None] & (t[None, :] <= stop[:, None] + 1e-9)
    bark = voted & (t <= BARK_MM + 1e-9)[None, :]
    inner = voted & ~bark
    X = np.concatenate([feats[bark], feats[wood], feats[outer], feats[inner]])
    y = np.r_[np.full(int(bark.sum()), BARK), np.full(int(wood.sum()), WOOD), np.full(int(outer.sum()), OUTER),
              np.full(int(inner.sum()), INNER)]
    return X, y


@dataclass
class Scorer:
    model: object
    cols: Tuple[int, ...]
    pooled: bool

    def predict(self, feats: np.ndarray) -> np.ndarray:
        shape = feats.shape[:-1]
        X = feats.reshape(-1, feats.shape[-1])[:, list(self.cols)]
        proba = self.model.predict_proba(X)
        cols = [i for i, c in enumerate(self.model.classes_) if c in (BARK, INNER)]
        return proba[:, cols].sum(axis=1).reshape(shape).astype(np.float32)


def _subsample(X: np.ndarray, y: np.ndarray, max_per_class: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if idx.size > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        keep.append(idx)
    keep = np.concatenate(keep)
    return X[keep], y[keep]


def fit_scorer(X: np.ndarray, y: np.ndarray, cols: Tuple[int, ...] = (0, 1, 2),
               pool: Optional[Tuple[np.ndarray, np.ndarray]] = None, case: str = "",
               max_per_class: int = 200_000, seed: int = 0) -> Scorer:
    """Gaussian naive Bayes with equal class priors; a log with too few bark examples uses the pool.

    Naive Bayes, not logistic regression: the examples are bark next to heartwood, which grey level
    alone separates, so a discriminative model puts all its weight on grey and then calls a darker
    sapwood band bark. Naive Bayes adds up each feature's evidence, so ring evidence still counts.
    """
    from sklearn.naive_bayes import GaussianNB

    pooled = False
    n_bark = int((np.asarray(y) == 1).sum())
    if n_bark < MIN_BARK_EXAMPLES:
        if pool is None:
            raise ValueError(f"{case}: only {n_bark} bark examples (< {MIN_BARK_EXAMPLES}) and no pool of "
                             "other logs' examples; rerun this log after the others have finished")
        X, y = pool
        pooled = True
        n_pool = int((np.asarray(y) == 1).sum())
        if n_pool < MIN_BARK_EXAMPLES:
            raise ValueError(f"{case}: only {n_bark} bark examples and the pool of other logs holds only "
                             f"{n_pool} (< {MIN_BARK_EXAMPLES}); rerun after more logs have finished")
    X, y = _subsample(np.asarray(X), np.asarray(y), max_per_class, seed)
    classes = np.unique(y)
    if BARK not in classes or WOOD not in classes:
        raise ValueError(f"{case}: bark and wood examples are both needed")
    # Variance floor: a feature that is very narrow in the examples (wood roughness) would otherwise
    # turn any small deviation into overwhelming evidence.
    def fit(Xf, yf):
        # Balanced bark vs not-bark: each side gets half the prior, split among its classes.
        cl = np.unique(yf)
        is_bark = np.isin(cl, (BARK, INNER))
        pri = np.where(is_bark, 0.5 / max(is_bark.sum(), 1), 0.5 / max((~is_bark).sum(), 1))
        return GaussianNB(priors=pri / pri.sum(), var_smoothing=VAR_SMOOTHING).fit(Xf[:, list(cols)], yf)

    if INNER in classes:
        # Inner-bark examples come from the models' bark depth, which sometimes runs into a sapwood
        # band. Keep only those a first model (without them) does not already call wood.
        first = Scorer(fit(X[y != INNER], y[y != INNER]), tuple(cols), pooled)
        inner = np.flatnonzero(y == INNER)
        p0 = first.predict(X[inner][:, None, :])[:, 0]
        drop = inner[p0 < INNER_MIN_P]
        keep = np.ones(len(y), dtype=bool)
        keep[drop] = False
        X, y = X[keep], y[keep]
    return Scorer(fit(X, y), tuple(cols), pooled)
