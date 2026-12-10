import numpy as np

from wood_seg.analysis import inner_bark as ib
from wood_seg.analysis import sapwood as sw


def _log(band_mm, seed=0, n=360, sp=0.8, gain=150.0, arc=None, gap=False):
    """Bark 6 mm, then wood with noisy rings; a bright band band_mm thick under the bark (optionally only on an arc of
    angles, radians [a0, a1))."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2
    r = np.hypot(yy - c, xx - c) * sp
    th = np.mod(np.arctan2(yy - c, xx - c), 2 * np.pi)
    R = 130.0
    L = np.zeros((n, n), np.uint8)
    L[r < R] = sw.BARK
    L[r < R - 6] = sw.WOOD
    ct = np.full((n, n), -1000.0)
    ct[r < R] = -500
    wood = r < R - 6
    ct[wood] = -250 + 40 * np.sin(2 * np.pi * r[wood] / 2.5)
    if band_mm:
        m = wood & (r > R - 6 - band_mm)
        if arc is not None:
            m &= (th >= arc[0]) & (th < arc[1])
        ct[m] += gain
    if gap:                                         # a lifted bark: a dark seam 1.0-1.8 mm under the edge, labelled wood
        ct[wood & (r > R - 6 - 1.8) & (r < R - 6 - 1.0)] = -900
    ct += rng.normal(0, 30, ct.shape)
    return ct, L, (sp, sp)


def test_band_thickness_found():
    ct, L, sp = _log(4.0)
    b = ib.band(sw.unwrap(ct, L, sp, depth_mm=30, n_harm=ib.N_HARM))
    assert b["visible"].mean() > 0.95
    assert abs(np.median(b["foot"]) - 4.0) < 0.75
    assert np.median(b["contrast"]) > 2


def test_no_band_not_visible():
    ct, L, sp = _log(0.0)
    b = ib.band(sw.unwrap(ct, L, sp, depth_mm=30, n_harm=ib.N_HARM))
    assert b["visible"].mean() < 0.1


def test_band_on_half_the_turn_only():
    ct, L, sp = _log(3.0, arc=(0.0, np.pi))
    s = sw.unwrap(ct, L, sp, depth_mm=30, n_harm=ib.N_HARM)
    b = ib.band(s)
    on = (s.theta > 0.2) & (s.theta < np.pi - 0.2)
    off = (s.theta > np.pi + 0.2) & (s.theta < 2 * np.pi - 0.2)
    assert b["visible"][on].mean() > 0.9
    assert b["visible"][off].mean() < 0.15
    t = ib.thickness(b)
    assert abs(np.median(t[on]) - 3.0) < 0.75 and np.all(t[off & ~b["visible"]] == 0)


def test_a_lifted_bark_seam_is_not_inner_bark():
    ct, L, sp = _log(0.0, gap=True)
    b = ib.band(sw.unwrap(ct, L, sp, depth_mm=30, n_harm=ib.N_HARM))
    assert b["visible"].mean() < 0.1
