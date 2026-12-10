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


def _blank(n=140, nz=120, radius=52.0):
    lab = np.zeros((n, n, nz), np.uint8)
    yy, xx = np.mgrid[:n, :n].astype(float)
    lab[np.hypot((yy - n / 2) * 0.8, (xx - n / 2) * 0.8) < radius] = 1
    return lab, yy, xx, np.tile(np.array([n / 2, n / 2]), (nz, 1))


def test_a_piece_long_along_the_log_is_not_called_level():
    lab, yy, xx, p = _blank()
    d = np.hypot((yy - 70) * 0.8, (xx - (70 + 40 / 0.8)) * 0.8)      # 40 mm out, 5 mm across, 60 slices long
    for z in range(30, 90):
        lab[:, :, z][(d < 5.0) & (lab[:, :, z] == 1)] = 2
    rows = knots.measure(lab, *knots.instances(lab, p, SP, 2), p, SP, 2)
    assert len(rows) == 1 and abs(rows[0]["inclination_deg"]) > 60
    assert rows[0]["kind"] == "knot" and rows[0]["steep"]          # a branch turned up the stem is still a knot


def test_thin_level_line_is_a_trace_and_split_pieces_merge():
    lab, yy, xx, p = _blank(n=220, radius=85.0)
    c = 110
    # one branch at azimuth 90 deg (along +rows), 3 mm thick from r=22 to 50 mm, a 6 mm label gap, then 10 mm wide to 75
    for t in np.arange(22, 50, 0.4):
        d = np.hypot((yy - (c + t / 0.8)) * 0.8, (xx - c) * 0.8)
        for z in range(58, 62):
            lab[:, :, z][(d < 2.0) & (lab[:, :, z] == 1)] = 2
    r = np.hypot((yy - c) * 0.8, (xx - c) * 0.8)
    for z in range(54, 66):
        lab[:, :, z][(r > 56) & (r < 75) & (np.abs(xx - c) * 0.8 < 5) & (yy > c) & (lab[:, :, z] == 1)] = 2
    inst, n = knots.instances(lab, p, SP, 2)
    rows = knots.measure(lab, inst, n, p, SP, 2)
    assert n == 2
    inner = min(rows, key=lambda r: r["r_in_mm"])
    assert inner["kind"] == "trace", inner
    pairs = knots.merge_candidates(rows)
    assert len(pairs) == 1 and pairs[0][0] == inner["knot"]
    merged, m, groups = knots.merge(inst, pairs)
    assert m == 1 and sorted(groups[1]) == [1, 2] and (merged[inst > 0] == 1).all()


def test_a_piece_hugging_the_bark_edge_is_edge_not_knot():
    lab, yy, xx, p = _blank()
    rr = np.hypot((yy - 70) * 0.8, (xx - 70) * 0.8)
    lab[(rr >= 52) & (rr < 56)] = knots.BARK                           # the bark layer round the wood
    d = np.hypot((yy - 70) * 0.8, (xx - (70 + 49.5 / 0.8)) * 0.8)     # 49.5 mm out of 52: within 6 mm of the edge
    for z in range(40, 70):
        lab[:, :, z][(d < 2.5) & (lab[:, :, z] == 1)] = 2
    rows = knots.measure(lab, *knots.instances(lab, p, SP, 2), p, SP, 2)
    assert len(rows) == 1 and rows[0]["depth_max_mm"] <= knots.EDGE_MM and rows[0]["kind"] == "edge"


def test_a_thin_strand_ending_in_a_shoot_is_a_trace_with_a_shoot():
    lab, yy, xx, p = _blank(n=220, radius=85.0)
    c = 110
    for t in np.arange(22, 62, 0.4):                                  # 4 mm strand, 40 mm long
        d = np.hypot((yy - (c + t / 0.8)) * 0.8, (xx - c) * 0.8)
        for z in range(58, 62):
            lab[:, :, z][(d < 2.0) & (lab[:, :, z] == 1)] = 2
    r = np.hypot((yy - c) * 0.8, (xx - c) * 0.8)
    for z in range(45, 75):                                           # a 12 mm wide body at its outer end
        lab[:, :, z][(r > 60) & (r < 68) & (np.abs(xx - c) * 0.8 < 6) & (yy > c) & (lab[:, :, z] == 1)] = 2
    rows = knots.measure(lab, *knots.instances(lab, p, SP, 2), p, SP, 2)
    assert len(rows) == 1
    assert rows[0]["kind"] == "trace" and knots.shoot(rows[0]), rows[0]


def test_two_knots_touching_show_two_lobes():
    lab, yy, xx, p = _blank(n=220, radius=85.0)
    c = 110
    for dx in (-6.0, 6.0):                                            # two 6 mm strands 12 mm apart, 40 mm long
        for t in np.arange(25, 65, 0.4):
            d = np.hypot((yy - (c + t / 0.8)) * 0.8, (xx - (c + dx / 0.8)) * 0.8)
            for z in range(55, 70):
                lab[:, :, z][(d < 3.0) & (lab[:, :, z] == 1)] = 2
    for z in range(55, 70):                                           # joined at their outer ends
        lab[:, :, z][(np.abs(yy - (c + 64 / 0.8)) < 2) & (np.abs(xx - c) * 0.8 < 7) & (lab[:, :, z] == 1)] = 2
    rows = knots.measure(lab, *knots.instances(lab, p, SP, 2), p, SP, 2)
    assert len(rows) == 1 and rows[0]["lobe_bins"] >= 3, rows[0]


def test_fragments_side_by_side_touch_and_big_neighbours_do_not():
    lab, yy, xx, p = _blank(n=220, radius=85.0)
    c = 110
    r = np.hypot((yy - c) * 0.8, (xx - c) * 0.8)
    az = np.degrees(np.arctan2(yy - c, xx - c))
    body = (r > 40) & (r < 70) & (np.abs(az - 90) < 6)                  # a knot body
    for z in range(40, 80):
        lab[:, :, z][body & (lab[:, :, z] == 1)] = 2
    frag = (r > 40) & (r < 50) & (np.abs(az - 90) < 4)                  # a small piece 1.6 mm along the log above it
    for z in range(81, 86):
        lab[:, :, z][frag & (lab[:, :, z] == 1)] = 2
    other = (r > 40) & (r < 70) & (np.abs(az + 90) < 6)                 # another knot on the other side
    for z in range(40, 80):
        lab[:, :, z][other & (lab[:, :, z] == 1)] = 2
    inst, n = knots.instances(lab, p, SP, 2)
    rows = knots.measure(lab, inst, n, p, SP, 2)
    assert n == 3
    pairs = knots.touching_pairs(inst, rows, SP)
    assert len(pairs) == 1
    big = max(rows, key=lambda r: r["volume_cm3"] if abs(r["azimuth_deg"] - 90) < 20 else 0)
    assert big["knot"] in pairs[0][:2]


def test_two_knots_joined_by_a_neck_are_split():
    """Two branches on one side of the stem 24 mm apart along the log, their labels joined by a thin bridge."""
    lab, yy, xx, p = _blank(n=220, radius=85.0)
    c = 110
    for z0 in (35, 65):
        for t in np.arange(25, 65, 0.4):
            d = np.hypot((yy - (c + t / 0.8)) * 0.8, (xx - c) * 0.8)
            for z in range(z0, z0 + 15):
                lab[:, :, z][(d < 3.5) & (lab[:, :, z] == 1)] = 2
    for z in range(50, 65):                                           # the bridge along the log at their outer ends
        lab[:, :, z][(np.abs(yy - (c + 62 / 0.8)) < 1) & (np.abs(xx - c) < 1) & (lab[:, :, z] == 1)] = 2
    inst, n = knots.instances(lab, p, SP, 2)
    rows = knots.measure(lab, inst, n, p, SP, 2)
    assert n == 1
    rows[0]["lobe_bins"] = max(rows[0]["lobe_bins"], 3)
    new, m, origin = knots.split_merged(inst, rows, SP, 2)
    assert m == 2
    za, zb = [np.argwhere(new == i)[:, 2].mean() for i in (1, 2)]   # the two parts are the two branches
    assert abs(za - zb) * 0.8 > 18


def test_one_thick_knot_is_not_split():
    lab, yy, xx, p = _blank(n=220, radius=85.0)
    c = 110
    for t in np.arange(25, 65, 0.4):
        d = np.hypot((yy - (c + t / 0.8)) * 0.8, (xx - c) * 0.8)
        for z in range(52, 72):
            lab[:, :, z][(d < 5.0 + 0.1 * (t - 25)) & (lab[:, :, z] == 1)] = 2
    inst, n = knots.instances(lab, p, SP, 2)
    rows = knots.measure(lab, inst, n, p, SP, 2)
    rows[0]["lobe_bins"] = 5                                           # even when flagged
    new, m, _ = knots.split_merged(inst, rows, SP)
    assert m == 1


def test_a_dead_knot_round_its_void_is_not_split():
    lab, yy, xx, p = _blank(n=220, radius=85.0)
    c = 110
    for t in np.arange(25, 70, 0.4):                                  # a 16 mm knot with a 9 mm void along its middle
        d = np.hypot((yy - (c + t / 0.8)) * 0.8, (xx - c) * 0.8)
        for z in range(50, 75):
            dz = (z - 62) * 0.8
            rr = np.hypot(np.hypot((yy - (c + t / 0.8)) * 0.8, 0) * 0, 0)
            ring = (np.hypot(0, dz) ** 2 + ((xx - c) * 0.8) ** 2) ** 0.5
            sl = lab[:, :, z]
            body = (np.abs((yy - (c + t / 0.8)) * 0.8) < 0.5) & (ring < 8.0)
            if 35 < t < 60:
                body &= ring > 4.5
            sl[body & (sl == 1)] = 2
    inst, n = knots.instances(lab, p, SP, 2)
    rows = knots.measure(lab, inst, n, p, SP, 2)
    assert n == 1
    rows[0]["lobe_bins"] = 5
    new, m, _ = knots.split_merged(inst, rows, SP, 2)
    assert m == 1


def test_a_knot_beside_an_open_crack_is_not_an_edge_piece():
    lab, yy, xx, p = _blank(n=220, radius=85.0)
    c = 110
    crack = (np.abs(xx - c) * 0.8 < 3) & (yy > c + 20 / 0.8)                # a 6 mm wide crack open to the outside
    for z in range(lab.shape[2]):
        lab[:, :, z][crack] = 0
    r = np.hypot((yy - c) * 0.8, (xx - c) * 0.8)
    piece = (r > 40) & (r < 55) & (xx > c + 3 / 0.8) & (xx < c + 8 / 0.8) & (yy > c)  # beside it, 40-55 mm out
    for z in range(50, 70):
        lab[:, :, z][piece & (lab[:, :, z] == 1)] = 2
    rows = knots.measure(lab, *knots.instances(lab, p, SP, 2), p, SP, 2)
    assert len(rows) == 1 and rows[0]["depth_max_mm"] > 25 and rows[0]["kind"] != "edge"
