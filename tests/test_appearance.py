"""A per-log learned filter for knot candidates, trained on the user's drawings (round 5 phase 2, 2026-11-14)."""
import numpy as np

from wood_seg.annotation import appearance as ap

ZO = (0.8, 0.8, 0.5)
WOOD_HU, KNOT_HU = -300.0, 50.0


def _vol(seed=0):
    rng = np.random.default_rng(seed)
    ct = (WOOD_HU + rng.normal(0, 15, (60, 60, 40))).astype(np.float32)        # smooth, dark wood
    lab = np.ones(ct.shape, np.uint8)
    return ct, lab, rng


def _knot(ct, rng, sl, hu=KNOT_HU):
    ct[sl] = hu + rng.normal(0, 60, ct[sl].shape)                                # bright and textured


def test_a_learned_filter_drops_candidates_unlike_the_drawn_ones():
    ct, lab, rng = _vol()
    pos, neg, groups = [], [], []
    for g in range(6):                                   # six drawn knots and six drawn wood areas
        sl = (slice(5 + 8 * g, 10 + 8 * g), slice(5, 10), slice(5, 10))
        _knot(ct, rng, sl)
        pos.append(sl)
        neg.append((slice(5 + 8 * g, 10 + 8 * g), slice(20, 25), slice(5, 10)))
    X, y, grp = [], [], []
    for g, (p, n) in enumerate(zip(pos, neg)):
        for sl, cls in ((p, True), (n, False)):
            v = np.nonzero(np.zeros(ct.shape, bool) | _mask(ct.shape, sl))
            X.append(ap.features(ct, v, ZO))
            y.append(np.full(len(v[0]), cls))
            grp.append(np.full(len(v[0]), g))
    model = ap.fit(np.concatenate(X), np.concatenate(y), np.concatenate(grp))
    assert model["used"] and model["acc"] >= 0.9
    lab[30:36, 40:46, 20:26] = ap.KNOT                   # a dark, smooth knot candidate: like the drawn wood
    _knot(ct, rng, (slice(10, 16), slice(40, 46), slice(20, 26)))
    lab[10:16, 40:46, 20:26] = ap.KNOT                   # a bright, textured one: like the drawn knots
    out, st = ap.filter_candidates(lab, ct, ap.KNOT, model, ZO)
    assert (out[30:36, 40:46, 20:26] == ap.WOOD).all()
    assert (out[10:16, 40:46, 20:26] == ap.KNOT).all()
    assert st["removed"] == 1 and st["kept"] == 1
    weak = dict(model, used=False)                       # held-out drawings below 0.9: nothing changes
    out2, st2 = ap.filter_candidates(lab, ct, ap.KNOT, weak, ZO)
    assert (out2 == lab).all() and st2["removed"] == 0


def test_too_few_drawings_give_no_model():
    X = np.zeros((10, 6))
    model = ap.fit(X, np.r_[np.ones(5, bool), np.zeros(5, bool)], np.arange(10))
    assert not model["used"]


def _mask(shape, sl):
    m = np.zeros(shape, bool)
    m[sl] = True
    return m


def test_features_by_chunks_equal_one_box_and_take_the_depth():
    # deferred minor of round 5: a large component's padded box was filtered whole; the plan's distance to the bark
    ct, lab, rng = _vol(1)
    v = np.nonzero(rng.random(ct.shape) < 0.01)
    a = ap.features(ct, v, ZO)
    b = ap.features(ct, v, ZO, chunk=5)
    assert np.allclose(a, b, atol=1e-3)
    d = np.arange(len(v[0]), dtype=np.float32)
    c = ap.features(ct, v, ZO, depth_mm=d)
    assert c.shape == (len(v[0]), a.shape[1] + 1) and np.allclose(c[:, -1], d)
