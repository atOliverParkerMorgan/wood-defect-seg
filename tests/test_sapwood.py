import numpy as np

from wood_seg.analysis import sapwood as sw


def _phantom(band: bool, seed: int = 0, n: int = 360, sp: float = 0.8):
    """A round log: bark 6 mm, then wood with noisy rings; optionally a sapwood band 20 mm deep, 120 HU darker."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2
    r = np.hypot(yy - c, xx - c) * sp
    R = 130.0
    L = np.zeros((n, n), np.uint8)
    L[r < R] = sw.BARK
    L[r < R - 6] = sw.WOOD
    ct = np.full((n, n), -1000.0)
    ct[r < R] = -500
    wood = r < R - 6
    ct[wood] = -250 + 40 * np.sin(2 * np.pi * r[wood] / 2.5)          # rings 2.5 mm apart
    if band:
        ct[wood & (r > R - 26)] -= 120
    ct += rng.normal(0, 30, ct.shape)
    return ct, L, (sp, sp)


def test_band_found_at_its_depth():
    ct, L, sp = _phantom(True)
    s = sw.unwrap(ct, L, sp, depth_mm=80)
    f = sw.feasibility(s)
    assert abs(f["depth_median_mm"] - 20.0) < 1.5
    assert f["median_z"] > 3
    assert all(x["step"] < 0 for x in f["sectors"])                    # the band above the step is darker


def test_no_band_scores_low():
    ct, L, sp = _phantom(False)
    f = sw.feasibility(sw.unwrap(ct, L, sp, depth_mm=80))
    assert f["median_z"] < 2


def test_edge_follows_the_bark_layer():
    ct, L, sp = _phantom(False)
    c, theta, r = sw.edge_radius(L, sp)
    assert np.allclose(r, 124.0, atol=1.2)
    assert sw.unwrap(ct, L, sp).has_bark.all()


def _phantom_wavy(seed: int = 1, n: int = 360, sp: float = 0.8, mean_mm: float = 20.0, amp_mm: float = 5.0):
    """As _phantom, the band's depth varying with angle: mean_mm + amp_mm * sin(2 theta)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2
    r = np.hypot(yy - c, xx - c) * sp
    th = np.arctan2(yy - c, xx - c)
    R = 130.0
    L = np.zeros((n, n), np.uint8)
    L[r < R] = sw.BARK
    L[r < R - 6] = sw.WOOD
    ct = np.full((n, n), -1000.0)
    ct[r < R] = -500
    wood = r < R - 6
    ct[wood] = -250 + 40 * np.sin(2 * np.pi * r[wood] / 2.5)
    depth = (R - 6) - r
    b = mean_mm + amp_mm * np.sin(2 * th)
    ct[wood & (depth < b)] -= 120
    ct += rng.normal(0, 30, ct.shape)
    return ct, L, (sp, sp), b


def test_boundary_follows_a_band_whose_depth_changes_with_angle():
    ct, L, sp, _ = _phantom_wavy()
    s = sw.unwrap(ct, L, sp, depth_mm=80)
    d, z = sw.boundary(s)
    true = 20.0 + 5.0 * np.sin(2 * s.theta)
    assert np.median(np.abs(d - true)) < 1.0
    assert np.percentile(np.abs(d - true), 95) < 2.5
    assert np.median(z) < -3                                           # a clear (darker-above) step


def test_boundary_without_a_band_is_weak():
    ct, L, sp = _phantom(False)
    d, z = sw.boundary(sw.unwrap(ct, L, sp, depth_mm=80))
    assert np.median(z) > -2.5


def test_paint_marks_sapwood_above_the_boundary_and_leaves_bark_out():
    ct, L, sp, b = _phantom_wavy()
    s = sw.unwrap(ct, L, sp, depth_mm=80)
    d = 20.0 + 5.0 * np.sin(2 * s.theta)
    out = sw.paint(L, sp, s.centre, s.theta, s.r_edge, d)
    assert set(np.unique(out)) <= {0, 1, 2}
    assert (out[L == sw.BARK] == 0).all() and (out[L == 0] == 0).all()
    wood = L == sw.WOOD
    n = L.shape[0]
    yy, xx = np.mgrid[:n, :n]
    depth = (130.0 - 6) - np.hypot(yy - (n - 1) / 2, xx - (n - 1) / 2) * sp[0]
    clear = wood & (np.abs(depth - b) > 1.5)                           # away from the boundary itself
    assert ((out == 2) == (depth < b))[clear].mean() > 0.99


def test_rings_counted_in_the_band():
    ct, L, sp = _phantom(True)
    s = sw.unwrap(ct, L, sp, depth_mm=80)
    prof = sw.sector_profiles(s)
    n = [sw.count_rings(s.depth, p, 20.0) for p in prof]
    assert all(abs(k - 8) <= 1 for k in n)                             # 20 mm of rings 2.5 mm apart
