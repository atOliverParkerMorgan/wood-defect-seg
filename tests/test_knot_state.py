import numpy as np

from wood_seg.analysis import knot_state as ks

Z = (0.8, 0.8, 0.8)


def _knot(void: bool, seed=0):
    """A box of wood (rings) with a bright knot running out along +x (x = r from the pith, 10..60 mm); optionally an air
    void 6 mm across in its outer part (r 45-51 mm), not labelled knot."""
    rng = np.random.default_rng(seed)
    n = 80
    zz, yy, xx = np.mgrid[:n, :n, :n].astype(float)
    r = 10 + xx * 0.8 * 50 / (n * 0.8)                     # 10..60 mm along x
    ct = -250 + 40 * np.sin(2 * np.pi * r / 2.5) + rng.normal(0, 25, (n, n, n))
    lab = np.ones((n, n, n), np.uint8)
    knot = np.hypot(yy - 40, zz - 40) * 0.8 < 7
    ct[knot] = 50 + rng.normal(0, 25, knot.sum())
    lab[knot] = 2
    if void:
        v = (np.hypot(yy - 40, zz - 40) * 0.8 < 3) & (r > 45) & (r < 51)
        ct[v] = -900
        lab[v] = 0
    return (lab == 2), ct, lab, r


def test_sound_knot():
    mask, ct, lab, r = _knot(False)
    f = ks.features(mask, ct, lab, r, Z)
    assert f["void_mm3"] < 1 and f["dark_share"] < 0.02 and f["knot_minus_wood_hu"] > 200
    assert ks.propose(f, {"rot_share": 0.0, "r_in_mm": 10, "r_out_mm": 60}) == "sound"


def test_knot_with_a_void_outside_is_partly_dead_from_the_void():
    mask, ct, lab, r = _knot(True)
    f = ks.features(mask, ct, lab, r, Z)
    assert f["void_mm3"] > ks.VOID_MIN_MM3
    assert 40 <= f["dead_from_r_mm"] <= 46
    assert ks.propose(f, {"rot_share": 0.0, "r_in_mm": 10, "r_out_mm": 60}) == "partly"
