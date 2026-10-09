"""Per-log bark-vs-wood probability."""
import numpy as np
import pytest

pytest.importorskip("sklearn")

from wood_seg.annotation.bark.score import (  # noqa: E402
    FEATURES, MIN_BARK_EXAMPLES, examples, features, fit_scorer, wood_stats,
)


def ringed_profiles(n=400, seed=0):
    """Rough bark (grey 600) to 6 mm, a darker ringed sapwood band (800) to 14 mm, ringed wood (1000)."""
    rng = np.random.default_rng(seed)
    t = np.arange(121) * 0.25
    rings = 150 * np.sin(2 * np.pi * t / 3.0)
    base = np.where(t < 6, 600.0, np.where(t < 14, 800.0 + rings, 1000.0 + rings))
    P = np.tile(base, (n, 1)) + rng.normal(0, 20, (n, 121))
    P[:, t < 6] += rng.normal(0, 120, (n, int((t < 6).sum())))
    valid = np.ones_like(P, dtype=bool)
    votes = np.tile(t < 6, (n, 1))
    return P.astype(np.float32), valid, votes


def test_sapwood_band_is_wood_not_bark():
    P, valid, votes = ringed_profiles(n=800)
    med, iqr = wood_stats(P, valid)
    F = features(P, valid, med, iqr)
    X, y = examples(F, valid, votes)
    p = fit_scorer(X, y).predict(F)
    assert p[:, :20].mean() > 0.8
    assert p[:, 28:52].mean() < 0.3
    assert p[:, 80:].mean() < 0.2


def test_depth_is_not_a_feature():
    assert FEATURES == ("grey", "rough", "rings")
    P, valid, _ = ringed_profiles(n=5)
    assert features(P, valid, *wood_stats(P, valid)).shape == (5, 121, 3)


def test_examples_need_both_votes_over_first_2mm():
    P, valid, votes = ringed_profiles(n=10)
    votes[:5, 4] = False
    _, y = examples(features(P, valid, *wood_stats(P, valid)), valid, votes)
    # 5 rows qualify; bark examples run down to 1 mm above the end of the voted bark (6 mm): 0-5 mm
    assert np.isin(y, (1, 3)).sum() == 5 * 21


def test_wood_examples_are_20_to_30mm():
    P, valid, votes = ringed_profiles(n=3)
    _, y = examples(features(P, valid, *wood_stats(P, valid)), valid, votes)
    assert (y == 0).sum() == 3 * 41


def test_scorer_falls_back_to_pool():
    rng = np.random.default_rng(0)
    X, y = rng.random((100, 3)), np.r_[np.ones(10), np.zeros(90)]
    pool = (rng.random((20000, 3)), np.r_[np.ones(10000), np.zeros(10000)])
    s = fit_scorer(X, y, pool=pool, case="DUB_X")
    assert s.pooled and MIN_BARK_EXAMPLES == 5000


def test_scorer_without_pool_raises():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="DUB_X"):
        fit_scorer(rng.random((100, 3)), np.r_[np.ones(10), np.zeros(90)], case="DUB_X")


def test_grey_only_scorer_uses_one_column():
    P, valid, votes = ringed_profiles(n=800)
    F = features(P, valid, *wood_stats(P, valid))
    s = fit_scorer(*examples(F, valid, votes), cols=(0,))
    assert s.cols == (0,) and s.predict(F).shape == (800, 121)


def test_too_small_pool_raises():
    rng = np.random.default_rng(0)
    pool = (rng.random((30, 3)), np.r_[np.ones(3), np.zeros(27)])
    with pytest.raises(ValueError, match="DUB_X"):
        fit_scorer(rng.random((100, 3)), np.r_[np.ones(10), np.zeros(90)], pool=pool, case="DUB_X")


def test_bare_rows_teach_that_outer_sapwood_is_wood():
    """Bark rows: rough bark over heartwood. Bare rows: a dark, weakly ringed sapwood band at the
    surface. With wood examples from the bare rows' outer 10 mm the band must not look like bark."""
    rng = np.random.default_rng(1)
    t = np.arange(121) * 0.25
    n = 1100
    P = np.empty((n, 121))
    bark_rows = np.arange(n) < 800
    heart = 1000 + 150 * np.sin(2 * np.pi * t / 3.0)
    sap = 650 + 40 * np.sin(2 * np.pi * t / 3.0)
    P[bark_rows] = np.where(t < 6, 600.0, heart) + rng.normal(0, 20, (800, 121))
    P[bark_rows, :24] += rng.normal(0, 120, (800, 24))
    P[~bark_rows] = np.where(t < 10, sap, heart) + rng.normal(0, 20, (300, 121))
    valid = np.ones_like(P, dtype=bool)
    votes = np.zeros_like(valid)
    votes[bark_rows] = t < 6
    bare = ~bark_rows
    F = features(P, valid, *wood_stats(P, valid))
    p = fit_scorer(*examples(F, valid, votes, bare_rows=bare)).predict(F)
    assert p[bark_rows][:, 4:20].mean() > 0.8          # 1-5 mm of real bark
    assert p[bare][:, 4:36].mean() < 0.3               # 1-9 mm of surface sapwood


def test_inner_bark_is_learned_from_the_full_voted_depth():
    """Rough outer bark (0-2 mm) over smooth inner bark (2-7 mm) over ringed wood: the inner bark,
    which looks nothing like the outer 1.5 mm, must still come out as bark."""
    rng = np.random.default_rng(2)
    t = np.arange(121) * 0.25
    n = 900
    heart = 1000 + 150 * np.sin(2 * np.pi * t / 3.0)
    inner = 850 + 60 * np.sin(2 * np.pi * t / 2.0)     # brighter than outer bark, faintly layered
    P = np.where(t < 2, 600.0, np.where(t < 7, inner, heart)) + rng.normal(0, 20, (n, 121))
    P[:, t < 2] += rng.normal(0, 120, (n, int((t < 2).sum())))
    valid = np.ones_like(P, dtype=bool)
    votes = np.tile(t < 7, (n, 1))
    F = features(P, valid, *wood_stats(P, valid))
    p = fit_scorer(*examples(F, valid, votes)).predict(F)
    assert p[:, 12:24].mean() > 0.8          # 3-6 mm: inner bark
    assert p[:, 36:].mean() < 0.2            # 9 mm and deeper: wood


def test_bark_examples_stop_above_the_voted_depth_and_the_cap():
    P, valid, votes = ringed_profiles(n=10)
    votes[:] = np.arange(121) * 0.25 < 20                # voters: bark down to 20 mm
    _, y = examples(features(P, valid, *wood_stats(P, valid)), valid, votes)
    from wood_seg.annotation.bark.score import BARK_DEEP_MAX_MM
    assert np.isin(y, (1, 3)).sum() == 10 * (int(BARK_DEEP_MAX_MM / 0.25) + 1)
