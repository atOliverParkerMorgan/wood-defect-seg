"""The pith line and knots as objects (analysis/pith.py, analysis/knots.py) on a synthetic log."""
import math

import numpy as np

from wood_seg.analysis import knots, pith

SP = (0.8, 0.8, 0.8)
N, NZ = 160, 40
PITH = (70.0, 86.0)                                   # off-centre pith (rows, cols)


def _log():
    yy, xx = np.mgrid[:N, :N].astype(float)
    r = np.hypot((yy - PITH[0]) * SP[0], (xx - PITH[1]) * SP[1])
    ring = 150 + 120 * np.cos(2 * np.pi * r / 3.0)    # growth rings 3 mm apart round the pith
    ct = np.repeat(ring[..., None], NZ, axis=2).astype(np.float32)
    rr = np.hypot((yy - N / 2) * SP[0], (xx - N / 2) * SP[1])
    lab = np.zeros((N, N, NZ), np.uint8)
    lab[rr < 55] = 1
    lab[(rr >= 55) & (rr < 60)] = 4
    ct[rr >= 60] = -1000
    # a whorl: three knots from the pith at 0, 120 and 240 degrees, 6 mm thick, touching at the pith
    zc = NZ // 2
    for ang in (0.0, 120.0, 240.0):
        a = math.radians(ang)
        for t in np.arange(0, 45, 0.4):
            cy, cx = PITH[0] + t * math.sin(a) / SP[0], PITH[1] + t * math.cos(a) / SP[1]
            d = np.hypot((yy - cy) * SP[0], (xx - cx) * SP[1])
            for z in range(zc - 4, zc + 4):
                lab[:, :, z][(d < 3.0) & (lab[:, :, z] == 1)] = 2
    return ct, lab


def test_pith_found_from_the_rings():
    ct, lab = _log()
    p = pith.pith_line(ct, lab, SP, 2, step=8)
    err = np.hypot(p[:, 0] - PITH[0], p[:, 1] - PITH[1]) * SP[0]
    assert np.nanmax(err) < 2.0                       # within 2 mm on every slice


def test_a_whorl_splits_into_its_three_knots_and_is_measured():
    ct, lab = _log()
    p = np.tile(np.array(PITH), (NZ, 1))
    inst, n = knots.instances(lab, p, SP, 2)
    assert n == 3
    assert (inst[lab == 2] > 0).mean() > 0.95         # the core voxels joined their knots
    rows = knots.measure(lab, inst, n, p, SP, 2)
    az = sorted(r["azimuth_deg"] for r in rows)
    assert all(min(abs(a - b), 360 - abs(a - b)) < 10 for a, b in zip(az, (0.0, 120.0, 240.0)))
    for r in rows:
        assert 4.0 < r["d_max_mm"] < 9.0              # 6 mm across (one axis 6.4 mm along the log: 8 slices)
        assert r["length_mm"] > 35 and r["r_in_mm"] < 6     # the voxels at the pith go to one of the three
        assert abs(r["inclination_deg"]) < 5


def test_match_finds_the_same_knots_and_their_errors():
    ct, lab = _log()
    p = np.tile(np.array(PITH), (NZ, 1))
    inst, n = knots.instances(lab, p, SP, 2)
    rows = knots.measure(lab, inst, n, p, SP, 2)
    pred = lab.copy()
    a = math.radians(240.0)
    sel = inst == max(r["knot"] for r in rows if abs(((r["azimuth_deg"] - 240 + 180) % 360) - 180) < 10)
    pred[sel] = 1                                     # the model misses the third knot
    pinst, pn = knots.instances(pred, p, SP, 2)
    prows = knots.measure(pred, pinst, pn, p, SP, 2)
    m = knots.match(inst, rows, pinst, prows)
    assert m["ref"] == 3 and m["matched"] == 2 and m["precision"] == 1.0
    assert abs(m["errors"]["d_max_mm"]["bias"]) < 0.5


def test_an_inclined_knot_keeps_its_true_diameter():
    """A knot rising 45 degrees along the log: radial cross-sections would read it 1.4 times too wide."""
    SPi = (0.8, 0.8, 0.8)
    n, nz = 120, 90
    lab = np.zeros((n, n, nz), np.uint8)
    yy, xx = np.mgrid[:n, :n].astype(float)
    rr = np.hypot((yy - 60) * 0.8, (xx - 60) * 0.8)
    lab[rr < 45] = 1
    zz = np.arange(nz) * 0.8
    for k in range(nz):                                  # axis: from the pith at z=10 mm, outward along +x and up
        t = (zz[k] - 10.0)                                # radial distance = rise (45 degrees)
        if t < 0 or t > 40:
            continue
        cx = 60 + t / 0.8
        d = np.hypot((yy - 60) * 0.8, (xx - cx) * 0.8 * 0.7071)   # circular across the axis: 8 mm diameter
        lab[:, :, k][(d < 4.0) & (lab[:, :, k] == 1)] = 2
    p = np.tile(np.array([60.0, 60.0]), (nz, 1))
    inst, k = knots.instances(lab, p, SPi, 2)
    rows = knots.measure(lab, inst, k, p, SPi, 2)
    big = max(rows, key=lambda r: r["volume_cm3"])
    assert 6.0 < big["d_max_mm"] < 11.0, big
    assert 35 < big["inclination_deg"] < 55
