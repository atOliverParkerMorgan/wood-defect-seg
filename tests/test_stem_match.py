import numpy as np
from scipy import ndimage as ndi

from wood_seg.analysis import stem_match as sm


def _face(seed, n=240):
    """A lobed section with bark, two knots and a crack; the pith off centre."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n].astype(float)
    cy = cx = n / 2
    th = np.arctan2(yy - cy, xx - cx)
    r0 = 90 + sum(rng.uniform(2, 6) * np.cos(k * th + rng.uniform(0, 6.3)) for k in range(2, 7))
    r = np.hypot(yy - cy, xx - cx)
    lab = np.zeros((n, n), np.uint8)
    lab[r <= r0] = 1
    lab[(r <= r0) & (r > r0 - 5)] = 4
    for a, rr in ((rng.uniform(0, 6.3), 50), (rng.uniform(0, 6.3), 70)):
        ky, kx = cy + rr * np.sin(a), cx + rr * np.cos(a)
        lab[np.hypot(yy - ky, xx - kx) < 6] = 2
    a = rng.uniform(0, 6.3)
    lab[(np.abs(th - a) < 0.03) & (r < 60)] = 5
    pith = (cy + 8, cx - 5)
    return lab, pith


def _rotated(lab, pith, deg, mirror):
    n = lab.shape[0]
    c = (n - 1) / 2
    py, px = pith
    if mirror:                                    # theta -> -theta: flip rows
        lab = lab[::-1]
        py = n - 1 - py
    out = ndi.rotate(lab, -deg, reshape=False, order=0)   # ndimage turns clockwise on screen for positive angles
    a = np.radians(deg)
    dy, dx = py - c, px - c
    return out, (c + dx * np.sin(a) + dy * np.cos(a), c + dx * np.cos(a) - dy * np.sin(a))


def test_a_cut_matches_itself_turned_and_mirrored():
    sp = (0.8, 0.8)
    lab, pith = _face(1)
    f1 = sm.face_features(lab, pith, sp)
    for deg, mirror in ((37, False), (200, True)):
        lab2, pith2 = _rotated(lab, pith, deg, mirror)
        f2 = sm.face_features(lab2, pith2, sp)
        m = sm.compare(f2, f1)                     # f1 turned onto f2
        assert m["mirror"] == mirror
        assert min(abs(m["shift_deg"] - deg), 360 - abs(m["shift_deg"] - deg)) <= 2
        assert m["outline_rms_mm"] < 1.0 and m["pith_mm"] < 2.0 and m["knot_corr"] > 0.6


def test_another_section_matches_worse():
    sp = (0.8, 0.8)
    lab, pith = _face(1)
    other, op = _face(2)
    f1 = sm.face_features(lab, pith, sp)
    twin = sm.face_features(*_rotated(lab, pith, 90, False), sp)
    m_twin = sm.compare(twin, f1)
    m_other = sm.compare(sm.face_features(other, op, sp), f1)
    assert m_twin["outline_rms_mm"] < m_other["outline_rms_mm"]
    assert m_twin["outline_corr"] > m_other["outline_corr"]
